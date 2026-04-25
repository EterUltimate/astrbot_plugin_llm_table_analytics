# -*- coding: utf-8 -*-
"""main.py — KV Cache 优化器 AstrBot 插件入口

基于 MLSys 2025 论文 "Optimizing LLM Queries in Relational Data Analytics Workloads"
实现 LLM 批量数据分析的 KV Cache 复用最大化。

核心功能:
- /kvcache_reorder — 消息重排优化（贪心/聚类策略）
- /kvcache_analyze — 缓存命中率分析
- /kvcache_batch — 批量 LLM 调用（并发 + 重试 + 重排）
- /kvcache_compare — 多策略对比
"""

from __future__ import annotations

import logging
from typing import Any

from astrbot.api.event import filter, AstrMessageEvent
from astrbot.api.star import Context, Star, register

from core import MessageReorderer, KVCachePromptBuilder
from pipeline import CacheOptimizer, BatchEngine
from utils.result_formatter import format_results

logger = logging.getLogger("kv_cache_optimizer")


@register("kv_cache_optimizer", "EterUltimate", "KV Cache 优化器", "1.0.0")
class KVCacheOptimizerPlugin(Star):
    """KV Cache 优化器插件主类。"""

    def __init__(self, context: Context) -> None:
        super().__init__(context)
        self.config = context.get_config() or {}
        self.default_metric = self.config.get("metric", "token_prefix")
        self.default_strategy = self.config.get("strategy", "greedy")
        self.max_concurrency = self.config.get("max_concurrency", 5)
        self.max_retries = self.config.get("max_retries", 3)
        self.system_prompt = self.config.get("system_prompt", "")
        logger.info(
            "KV Cache 优化器已加载 | metric=%s strategy=%s concurrency=%d",
            self.default_metric,
            self.default_strategy,
            self.max_concurrency,
        )

    # ------------------------------------------------------------------ #
    # 内部辅助
    # ------------------------------------------------------------------ #

    def _get_provider(self) -> Any:
        """获取当前 LLM Provider。"""
        provider = self.context.get_using_provider()
        if not provider:
            raise RuntimeError("当前未配置 LLM Provider")
        return provider

    async def _llm_call(self, prompt: str) -> str:
        """调用 LLM 获取响应。"""
        provider = self._get_provider()
        resp = await provider.text_chat(
            prompt=prompt,
            session_id="kvcache_batch",
        )
        return resp.completion_text

    def _parse_messages(self, text: str) -> list[str]:
        """从用户输入解析消息列表（按换行或分号分隔）。"""
        msgs = [m.strip() for m in text.replace(";", "\n").split("\n") if m.strip()]
        return msgs

    # ------------------------------------------------------------------ #
    # 命令: 消息重排
    # ------------------------------------------------------------------ #

    @filter.command("kvcache_reorder")
    async def cmd_reorder(self, event: AstrMessageEvent) -> None:
        """消息重排优化。

        用法: /kvcache_reorder [greedy|cluster|sequential]
        发送消息列表（每行一条），返回重排后的顺序和统计。
        """
        args = event.message_str.strip().split()
        strategy = args[0] if args else self.default_strategy

        yield event.plain_result(
            f"请输入消息列表（每行一条），策略: {strategy}\n发送 /done 结束输入"
        )

        # 收集多行输入
        lines: list[str] = []
        async for msg_event in event.wait_for():
            text = msg_event.message_str.strip()
            if text.lower() == "/done":
                break
            lines.append(text)
            if len(lines) >= 50:
                yield event.plain_result("⚠️ 已达 50 条上限，自动结束")
                break

        if not lines:
            yield event.plain_result("❌ 未收到任何消息")
            return

        reorderer = MessageReorderer(metric=self.default_metric)
        reordered, order, stats = reorderer.reorder(lines, strategy=strategy)

        report_lines = [
            f"📊 重排策略: {strategy}",
            f"📋 消息数量: {len(lines)}",
            f"🔗 平均前缀共享: {stats['avg_prefix_len']} tokens",
            f"📈 预估缓存命中率: {stats['estimated_cache_hit_rate']:.2%}",
            "",
            "🔀 重排顺序:",
        ]
        for i, idx in enumerate(order, 1):
            preview = (
                reordered[i - 1][:40] + "..."
                if len(reordered[i - 1]) > 40
                else reordered[i - 1]
            )
            report_lines.append(f"  {i}. [{idx}] {preview}")

        yield event.plain_result("\n".join(report_lines))

    # ------------------------------------------------------------------ #
    # 命令: 缓存分析
    # ------------------------------------------------------------------ #

    @filter.command("kvcache_analyze")
    async def cmd_analyze(self, event: AstrMessageEvent) -> None:
        """缓存命中率分析。

        用法: /kvcache_analyze
        分析当前对话上下文的 KV Cache 复用潜力。
        """
        messages = self._parse_messages(event.message_str)
        if not messages:
            yield event.plain_result("❌ 请输入要分析的消息列表（每行一条）")
            return

        builder = KVCachePromptBuilder(
            system_prompt=self.system_prompt,
            metric=self.default_metric,
        )

        reordered, _order, _stats = MessageReorderer(
            metric=self.default_metric
        ).reorder(messages)
        optimized = builder.build_optimized_prompts(reordered)
        report = builder.build_cache_report(messages, optimized)

        yield event.plain_result(report)

    # ------------------------------------------------------------------ #
    # 命令: 批量调用
    # ------------------------------------------------------------------ #

    @filter.command("kvcache_batch")
    async def cmd_batch(self, event: AstrMessageEvent) -> None:
        """批量 LLM 调用（自动重排 + 并发）。

        用法: /kvcache_batch [task_description]
        发送消息列表，自动重排后批量调用 LLM。
        """
        task = event.message_str.strip()

        yield event.plain_result(
            f"请输入消息列表（每行一条），发送 /done 结束\n任务描述: {task or '（无）'}"
        )

        lines: list[str] = []
        async for msg_event in event.wait_for():
            text = msg_event.message_str.strip()
            if text.lower() == "/done":
                break
            lines.append(text)
            if len(lines) >= 50:
                yield event.plain_result("⚠️ 已达 50 条上限")
                break

        if not lines:
            yield event.plain_result("❌ 未收到任何消息")
            return

        # 优化
        optimizer = CacheOptimizer(
            metric=self.default_metric,
            strategy=self.default_strategy,
            system_prompt=self.system_prompt,
        )
        result = optimizer.optimize(lines, task=task)

        yield event.plain_result(
            f"🚀 优化完成 | 策略: {result.strategy}\n"
            f"📈 预估缓存命中率: {result.cache_estimate.get('overall_hit_rate', 0):.2%}\n"
            f"⏳ 开始批量调用（并发: {self.max_concurrency}）..."
        )

        # 批量调用
        engine = BatchEngine(
            llm_call_fn=self._llm_call,
            max_concurrency=self.max_concurrency,
            max_retries=self.max_retries,
        )

        async def _progress(done: int, total: int, success: int) -> None:
            if done % 5 == 0 or done == total:
                yield event.plain_result(f"⏳ 进度: {done}/{total} ({success} 成功)")

        batch_result = await engine.process(result.optimized_prompts)

        # 格式化输出
        formatted = format_results(batch_result.results, fmt="markdown")
        summary = batch_result.to_summary()

        yield event.plain_result(
            f"✅ {summary}\n\n{formatted}\n\n📊 缓存报告:\n{result.cache_report}"
        )

    # ------------------------------------------------------------------ #
    # 命令: 策略对比
    # ------------------------------------------------------------------ #

    @filter.command("kvcache_compare")
    async def cmd_compare(self, event: AstrMessageEvent) -> None:
        """多策略缓存命中率对比。

        用法: /kvcache_compare
        对比 sequential / greedy / cluster 三种策略的缓存命中率。
        """
        messages = self._parse_messages(event.message_str)
        if not messages:
            yield event.plain_result("❌ 请输入要对比的消息列表（每行一条）")
            return

        optimizer = CacheOptimizer(
            metric=self.default_metric,
            system_prompt=self.system_prompt,
        )
        comparison = optimizer.compare_strategies(messages)

        lines = [
            "📊 策略对比结果",
            "",
            "| 策略 | 命中率 | 平均相邻命中率 | 总共享 tokens | 平均前缀长度 |",
            "|------|--------|----------------|---------------|--------------|",
        ]
        for strategy, data in comparison["strategies"].items():
            marker = " 🏆" if strategy == comparison["best_strategy"] else ""
            lines.append(
                f"| {strategy}{marker} | {data['hit_rate']:.2%} | "
                f"{data['avg_pair_rate']:.2%} | {data['total_shared_tokens']} | "
                f"{data['avg_prefix_len']:.1f} |"
            )

        lines.append("")
        lines.append(
            f"🏆 最佳策略: {comparison['best_strategy']} "
            f"({comparison['best_hit_rate']:.2%})"
        )

        yield event.plain_result("\n".join(lines))

    # ------------------------------------------------------------------ #
    # 命令: 帮助
    # ------------------------------------------------------------------ #

    @filter.command("kvcache_help")
    async def cmd_help(self, event: AstrMessageEvent) -> None:
        """显示帮助信息。"""
        help_text = """
🚀 KV Cache 优化器 — 基于 MLSys 2025 论文实现

核心思路: 通过重排消息顺序最大化相邻消息间的 token 前缀共享，
从而提高推理引擎的 KV Cache 复用率，降低批量 LLM 调用成本。

命令:
  /kvcache_reorder [strategy]  — 消息重排优化
  /kvcache_analyze             — 缓存命中率分析
  /kvcache_batch [task]        — 批量 LLM 调用（自动重排+并发）
  /kvcache_compare             — 多策略对比
  /kvcache_help                — 显示此帮助

策略:
  greedy     — 贪心策略（默认）
  cluster    — 聚类策略
  sequential — 原始顺序（对照组）

相似度度量:
  token_prefix  — Token 前缀共享长度（默认）
  jaccard       — Jaccard 相似度
  edit_distance — 编辑距离
        """.strip()
        yield event.plain_result(help_text)

    # ------------------------------------------------------------------ #
    # 生命周期
    # ------------------------------------------------------------------ #

    async def terminate(self) -> None:
        """插件卸载时清理资源。"""
        logger.info("KV Cache 优化器已卸载")
