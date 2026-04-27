# -*- coding: utf-8 -*-
"""main.py — KV Cache 优化器 AstrBot 插件入口（重构版）

基于 MLSys 2025 论文 "Optimizing LLM Queries in Relational Data Analytics Workloads"
实现 LLM 批量数据分析的 KV Cache 复用最大化。

重构重点：
- 引入语义相似度计算
- 动态策略推荐与自适应优化
- 高级重排算法（DP/模拟退火/分层）
- 缓存预热机制
- 自适应并发控制
"""

from __future__ import annotations

import logging
from typing import Any

from astrbot.api.event import filter, AstrMessageEvent
from astrbot.api.star import Context, Star, register

from core import MessageReorderer, KVCachePromptBuilder
from core.advanced_reorder import AdvancedReorderer
from core.cache_predictor import CacheHitPredictor
from core.prompt_optimizer import PromptStructureOptimizer
from pipeline import CacheOptimizer, BatchEngine
from pipeline.adaptive_batch_engine import AdaptiveBatchEngine
from pipeline.smart_optimizer import SmartOptimizer
from utils.result_formatter import format_results

logger = logging.getLogger("kv_cache_optimizer")


@register("kv_cache_optimizer", "EterUltimate", "KV Cache 优化器 v2", "2.0.0")
class KVCacheOptimizerPlugin(Star):
    """KV Cache 优化器插件主类（重构版）。"""

    def __init__(self, context: Context) -> None:
        super().__init__(context)
        self.config = context.get_config() or {}

        # 基础配置
        self.default_metric = self.config.get("metric", "token_prefix")
        self.default_strategy = self.config.get("strategy", "auto")
        self.max_concurrency = self.config.get("max_concurrency", 5)
        self.max_retries = self.config.get("max_retries", 3)
        self.system_prompt = self.config.get("system_prompt", "")

        # 高级配置
        self.enable_prediction = self.config.get("enable_prediction", True)
        self.enable_warmup = self.config.get("enable_warmup", True)
        self.enable_semantic = self.config.get("enable_semantic", True)
        self.adaptive_concurrency = self.config.get("adaptive_concurrency", True)
        self.history_file = self.config.get("history_file", "")

        # 初始化智能优化器
        self.smart_optimizer = SmartOptimizer(
            metric=self.default_metric,
            system_prompt=self.system_prompt,
            max_context_tokens=self.config.get("max_context_tokens", 4000),
            history_file=self.history_file or None,
            enable_prediction=self.enable_prediction,
            enable_warmup=self.enable_warmup,
        )

        logger.info(
            "KV Cache 优化器 v2 已加载 | metric=%s strategy=%s "
            "concurrency=%d prediction=%s warmup=%s semantic=%s",
            self.default_metric,
            self.default_strategy,
            self.max_concurrency,
            self.enable_prediction,
            self.enable_warmup,
            self.enable_semantic,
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
    # 命令: 智能重排
    # ------------------------------------------------------------------ #

    @filter.command("kvcache_reorder")
    async def cmd_reorder(self, event: AstrMessageEvent) -> None:
        """智能消息重排优化。

        用法: /kvcache_reorder [greedy|cluster|sequential|auto] [basic|advanced]
        发送消息列表（每行一条），返回重排后的顺序和统计。
        """
        args = event.message_str.strip().split()
        strategy = args[0] if len(args) > 0 else "auto"
        algorithm = args[1] if len(args) > 1 else "auto"

        yield event.plain_result(
            f"🚀 智能重排模式\n"
            f"策略: {strategy} | 算法: {algorithm}\n"
            f"请输入消息列表（每行一条），发送 /done 结束输入"
        )

        # 收集多行输入
        lines: list[str] = []
        async for msg_event in event.wait_for():
            text = msg_event.message_str.strip()
            if text.lower() == "/done":
                break
            lines.append(text)
            if len(lines) >= 100:
                yield event.plain_result("⚠️ 已达 100 条上限，自动结束")
                break

        if not lines:
            yield event.plain_result("❌ 未收到任何消息")
            return

        # 执行智能优化
        result = self.smart_optimizer.optimize(
            lines,
            strategy=strategy,
            algorithm=algorithm,
        )

        # 构建报告
        report_lines = [
            f"📊 重排报告",
            f"",
            f"策略: {result.strategy} | 算法: {result.algorithm}",
            f"消息数量: {len(lines)}",
            f"",
            f"📈 缓存预测:",
            f"  整体命中率: {result.cache_estimate.get('overall_hit_rate', 0):.2%}",
            f"  平均相邻命中率: {result.cache_estimate.get('avg_pair_rate', 0):.2%}",
            f"  最佳相邻命中率: {result.cache_estimate.get('best_pair_rate', 0):.2%}",
        ]

        # 显示推荐信息
        if result.recommendation:
            rec = result.recommendation
            report_lines.extend([
                f"",
                f"🤖 智能推荐:",
                f"  推荐策略: {rec.get('recommended_strategy', 'N/A')}",
            ])

        # 显示重排顺序
        report_lines.extend([
            f"",
            f"🔀 重排顺序（前 10 条）:",
        ])
        for i, idx in enumerate(result.order[:10], 1):
            preview = (
                result.reordered_messages[i - 1][:40] + "..."
                if len(result.reordered_messages[i - 1]) > 40
                else result.reordered_messages[i - 1]
            )
            report_lines.append(f"  {i}. [{idx}] {preview}")

        if len(result.order) > 10:
            report_lines.append(f"  ... 共 {len(result.order)} 条")

        yield event.plain_result("\n".join(report_lines))

    # ------------------------------------------------------------------ #
    # 命令: 缓存分析
    # ------------------------------------------------------------------ #

    @filter.command("kvcache_analyze")
    async def cmd_analyze(self, event: AstrMessageEvent) -> None:
        """智能缓存命中率分析。

        用法: /kvcache_analyze
        分析当前对话上下文的 KV Cache 复用潜力，对比多种策略。
        """
        messages = self._parse_messages(event.message_str)
        if not messages:
            yield event.plain_result("❌ 请输入要分析的消息列表（每行一条）")
            return

        yield event.plain_result(f"🔍 正在分析 {len(messages)} 条消息的缓存潜力...")

        # 全策略对比
        comparison = self.smart_optimizer.compare_all_strategies(messages)

        lines = [
            "📊 智能缓存分析报告",
            "",
            f"消息数量: {len(messages)}",
            "",
            "═══ 策略对比 ═══",
            "",
            "| 策略+算法 | 命中率 | 平均相邻命中率 |",
            "|-----------|--------|----------------|",
        ]

        for key, data in comparison["comparisons"].items():
            if "error" in data:
                continue
            marker = " 🏆" if key == f"{comparison['best_config']['strategy']}_{comparison['best_config']['algorithm']}" else ""
            lines.append(
                f"| {key}{marker} | {data['hit_rate']:.2%} | "
                f"{data['avg_pair_rate']:.2%} |"
            )

        lines.extend([
            "",
            f"🏆 {comparison['recommendation']}",
        ])

        # 详细报告
        best_result = self.smart_optimizer.optimize(
            messages,
            strategy=comparison["best_config"]["strategy"],
            algorithm=comparison["best_config"]["algorithm"],
        )

        lines.extend([
            "",
            best_result.cache_report,
        ])

        yield event.plain_result("\n".join(lines))

    # ------------------------------------------------------------------ #
    # 命令: 批量调用
    # ------------------------------------------------------------------ #

    @filter.command("kvcache_batch")
    async def cmd_batch(self, event: AstrMessageEvent) -> None:
        """智能批量 LLM 调用（自动重排 + 自适应并发）。

        用法: /kvcache_batch [task_description]
        发送消息列表，自动重排后批量调用 LLM。
        """
        task = event.message_str.strip()

        yield event.plain_result(
            f"🚀 智能批量调用模式\n"
            f"请输入消息列表（每行一条），发送 /done 结束\n"
            f"任务描述: {task or '（无）'}"
        )

        lines: list[str] = []
        async for msg_event in event.wait_for():
            text = msg_event.message_str.strip()
            if text.lower() == "/done":
                break
            lines.append(text)
            if len(lines) >= 100:
                yield event.plain_result("⚠️ 已达 100 条上限")
                break

        if not lines:
            yield event.plain_result("❌ 未收到任何消息")
            return

        # 智能优化
        yield event.plain_result(f"🧠 正在优化 {len(lines)} 条消息...")

        result = self.smart_optimizer.optimize(
            lines,
            task=task,
            strategy="auto",
            algorithm="auto",
        )

        # 缓存预热
        if result.warmup_prompts:
            yield event.plain_result(
                f"🔥 执行缓存预热（{len(result.warmup_prompts)} 个前缀）..."
            )
            for warmup_prompt in result.warmup_prompts:
                try:
                    await self._llm_call(warmup_prompt)
                except Exception as e:
                    logger.warning("缓存预热失败: %s", e)

        yield event.plain_result(
            f"✅ 优化完成\n"
            f"策略: {result.strategy} | 算法: {result.algorithm}\n"
            f"预估缓存命中率: {result.cache_estimate.get('overall_hit_rate', 0):.2%}\n"
            f"开始批量调用（自适应并发）..."
        )

        # 自适应批量调用
        engine = AdaptiveBatchEngine(
            llm_call_fn=self._llm_call,
            max_concurrency=self.max_concurrency,
            max_retries=self.max_retries,
            adaptive_concurrency=self.adaptive_concurrency,
            cache_aware_scheduling=True,
        )

        async def _progress(done: int, total: int, success: int) -> None:
            if done % 5 == 0 or done == total:
                yield event.plain_result(f"⏳ 进度: {done}/{total} ({success} 成功)")

        batch_result = await engine.process(result.optimized_prompts)

        # 格式化输出
        formatted = format_results(batch_result.results, fmt="markdown")

        # 构建结果报告
        report_lines = [
            f"✅ {batch_result.to_summary()}",
            f"",
            f"📊 调度信息:",
            f"  实际并发数: {batch_result.scheduling_info.get('concurrency', 'N/A')}",
            f"  缓存感知调度: {'启用' if batch_result.scheduling_info.get('cache_aware') else '禁用'}",
        ]

        if batch_result.cache_stats:
            report_lines.extend([
                f"",
                f"💾 缓存统计:",
                f"  预估缓存命中: {batch_result.cache_stats.get('estimated_hits', 0)}",
                f"  预估缓存未命中: {batch_result.cache_stats.get('estimated_misses', 0)}",
                f"  实际命中率: {batch_result.cache_stats.get('actual_hit_rate', 0):.2%}",
                f"  平均响应时间: {batch_result.cache_stats.get('avg_response_time', 0):.3f}s",
            ])

        report_lines.extend([
            f"",
            f"📋 结果:",
            formatted,
        ])

        yield event.plain_result("\n".join(report_lines))

        # 记录反馈用于改进预测模型
        estimated_rate = result.cache_estimate.get("overall_hit_rate", 0)
        actual_rate = batch_result.cache_stats.get("actual_hit_rate", 0)
        if actual_rate > 0:
            self.smart_optimizer.record_feedback(
                strategy=result.strategy,
                estimated_rate=estimated_rate,
                actual_rate=actual_rate,
                messages=lines,
            )

    # ------------------------------------------------------------------ #
    # 命令: 策略对比
    # ------------------------------------------------------------------ #

    @filter.command("kvcache_compare")
    async def cmd_compare(self, event: AstrMessageEvent) -> None:
        """全策略缓存命中率对比（含高级算法）。

        用法: /kvcache_compare
        对比 sequential / greedy / cluster × basic / advanced 组合。
        """
        messages = self._parse_messages(event.message_str)
        if not messages:
            yield event.plain_result("❌ 请输入要对比的消息列表（每行一条）")
            return

        yield event.plain_result(f"🔬 正在对比 {len(messages)} 条消息的全策略组合...")

        comparison = self.smart_optimizer.compare_all_strategies(messages)

        lines = [
            "📊 全策略对比结果",
            "",
            "| 配置 | 命中率 | 平均相邻命中率 | 总共享 tokens |",
            "|------|--------|----------------|---------------|",
        ]

        for key, data in comparison["comparisons"].items():
            if "error" in data:
                continue
            is_best = key == f"{comparison['best_config']['strategy']}_{comparison['best_config']['algorithm']}"
            marker = " 🏆" if is_best else ""
            lines.append(
                f"| {key}{marker} | {data['hit_rate']:.2%} | "
                f"{data['avg_pair_rate']:.2%} | {data.get('total_shared_tokens', 'N/A')} |"
            )

        lines.extend([
            "",
            f"🏆 {comparison['recommendation']}",
        ])

        yield event.plain_result("\n".join(lines))

    # ------------------------------------------------------------------ #
    # 命令: 预测器统计
    # ------------------------------------------------------------------ #

    @filter.command("kvcache_stats")
    async def cmd_stats(self, event: AstrMessageEvent) -> None:
        """显示优化器统计信息。

        用法: /kvcache_stats
        """
        stats = self.smart_optimizer.get_statistics()

        lines = [
            "📈 KV Cache 优化器统计",
            "",
            "═══ 配置 ═══",
            f"相似度度量: {stats['config']['metric']}",
            f"最大上下文: {stats['config']['max_context_tokens']} tokens",
            f"预测启用: {'是' if stats['config']['enable_prediction'] else '否'}",
            f"预热启用: {'是' if stats['config']['enable_warmup'] else '否'}",
        ]

        if "prediction" in stats:
            pred = stats["prediction"]
            lines.extend([
                "",
                "═══ 预测模型 ═══",
                f"历史记录数: {pred.get('total_records', 0)}",
            ])
            for strategy, sstats in pred.get("strategy_stats", {}).items():
                lines.append(
                    f"  {strategy}: {sstats['total_calls']} 次调用, "
                    f"可靠性 {sstats['reliability']:.2f}"
                )

        if "warmup" in stats:
            lines.extend([
                "",
                "═══ 缓存预热 ═══",
                f"已预热前缀数: {stats['warmup']['warmed_prefixes_count']}",
            ])

        yield event.plain_result("\n".join(lines))

    # ------------------------------------------------------------------ #
    # 命令: 帮助
    # ------------------------------------------------------------------ #

    @filter.command("kvcache_help")
    async def cmd_help(self, event: AstrMessageEvent) -> None:
        """显示帮助信息。"""
        help_text = """
🚀 KV Cache 优化器 v2 — 智能缓存优化

基于 MLSys 2025 论文实现，引入语义相似度、自适应策略和高级算法。

核心改进:
  • 语义相似度计算 — 结合 token 前缀 + 结构 + 语义
  • 动态策略推荐 — 基于历史数据自动选择最优策略
  • 高级重排算法 — DP 精确解 / 模拟退火 / 分层重排
  • 缓存预热 — 预加载高频共享前缀
  • 自适应并发 — 根据缓存特征动态调整并发数

命令:
  /kvcache_reorder [strategy] [algorithm]  — 智能消息重排
  /kvcache_analyze                          — 全策略缓存分析
  /kvcache_batch [task]                     — 智能批量调用
  /kvcache_compare                          — 全策略对比
  /kvcache_stats                            — 优化器统计
  /kvcache_help                             — 显示此帮助

策略:
  auto       — 自动推荐（默认）
  greedy     — 贪心策略
  cluster    — 聚类策略
  sequential — 原始顺序（对照组）

算法:
  auto      — 自动选择（默认）
  basic     — 基础算法（贪心/聚类）
  advanced  — 高级算法（DP/模拟退火/分层）

配置项（_conf_schema.json）:
  enable_prediction      — 启用命中率预测
  enable_warmup          — 启用缓存预热
  enable_semantic        — 启用语义相似度
  adaptive_concurrency   — 启用自适应并发
  history_file           — 历史数据文件路径
        """.strip()
        yield event.plain_result(help_text)

    # ------------------------------------------------------------------ #
    # 生命周期
    # ------------------------------------------------------------------ #

    async def terminate(self) -> None:
        """插件卸载时清理资源。"""
        logger.info("KV Cache 优化器 v2 已卸载")
