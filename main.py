# -*- coding: utf-8 -*-
"""main.py — AstrBot 插件入口

基于 MLSys 2025 论文 "Optimizing LLM Queries in Relational Data Analytics Workloads"
实现 LLM 表格数据分析优化插件。

核心流程:
1. 用户上传 CSV/Excel 文件 + 指定分析任务
2. 加载表格 → 字段排序 → 行排序 → 构建 KV Cache 优化 prompt
3. 批量调用 LLM → 收集结果 → 格式化输出
"""

from __future__ import annotations

import logging
import os
from typing import Any

from astrbot.api import star
from astrbot.api.event import filter, AstrMessageEvent

from .optimizer.row_reorder import RowReorderer
from .optimizer.field_reorder import FieldReorderer
from .optimizer.prompt_builder import PromptBuilder
from .processor.batch_processor import BatchProcessor
from .processor.task_registry import TaskRegistry
from .utils.table_loader import load_table
from .utils.result_formatter import format_results

logger = logging.getLogger("llm_table_analytics")


class LLMTableAnalyticsPlugin(star.Star):
    """LLM 表格数据分析优化插件。"""

    def __init__(self, context: star.Context) -> None:
        self.context = context
        self.task_registry = TaskRegistry()
        logger.info("LLM Table Analytics 插件已加载")

    # ------------------------------------------------------------------
    # 命令: /table_analyze — 分析表格
    # ------------------------------------------------------------------

    @filter.command("table_analyze")
    async def table_analyze(self, event: AstrMessageEvent) -> None:
        """分析表格数据。用法:
        /table_analyze <文件路径> [任务名] [--参数]
        示例:
          /table_analyze data.csv classification --categories=positive,negative,neutral
          /table_analyze data.xlsx sentiment_analysis
        """
        msg = event.get_message_str().strip()
        parts = msg.split(maxsplit=2)
        if len(parts) < 2:
            yield event.plain_result(
                "用法: /table_analyze <文件路径> [任务名] [--参数]\n"
                "示例: /table_analyze data.csv classification --categories=A,B,C"
            )
            return

        file_path = parts[1]
        task_name = "custom"
        extra_params: dict[str, Any] = {}

        if len(parts) >= 3:
            rest = parts[2]
            # 解析任务名和参数
            rest_parts = rest.split("--", maxsplit=1)
            task_name = rest_parts[0].strip() or "custom"
            if len(rest_parts) > 1:
                extra_params = self._parse_params("--" + rest_parts[1])

        # 检查文件
        if not os.path.isfile(file_path):
            yield event.plain_result(f"❌ 文件不存在: {file_path}")
            return

        yield event.plain_result(f"📂 正在加载文件: {file_path} ...")

        try:
            # 1. 加载表格
            rows, fields, fmt = load_table(file_path, max_rows=1000)
            yield event.plain_result(
                f"✅ 加载完成: {len(rows)} 行 × {len(fields)} 列 ({fmt})"
            )
        except Exception as e:
            yield event.plain_result(f"❌ 加载失败: {e}")
            return

        # 2. 获取任务模板
        task = self.task_registry.get(task_name)
        if task is None:
            # 自定义任务
            task_desc = task_name
        else:
            # 检查必需参数
            missing = [p for p in task.required_params if p not in extra_params]
            if missing:
                yield event.plain_result(
                    f"❌ 任务 '{task_name}' 缺少必需参数: {', '.join(missing)}"
                )
                return
            task_desc = self.task_registry.build_task_prompt(
                task_name, fields, extra_params
            )

        yield event.plain_result(f"🎯 任务: {task_name}\n📝 {task_desc[:200]}...")

        # 3. 字段排序
        field_reorderer = FieldReorderer()
        rows_field_reordered, field_order, field_metrics = field_reorderer.reorder(rows)
        yield event.plain_result(
            f"🔀 字段排序: {field_order[:5]}{'...' if len(field_order) > 5 else ''}"
        )

        # 4. 行排序
        config = self._get_config()
        metric = config.get("similarity_metric", "jaccard")
        row_reorderer = RowReorderer(metric=metric)
        rows_reordered, row_order, prefix_stats = row_reorderer.reorder(
            rows_field_reordered, field_order
        )
        yield event.plain_result(
            f"🔀 行排序完成: 平均前缀增益 {prefix_stats['avg_prefix_len']} tokens/行"
        )

        # 5. 构建 prompts
        prompt_builder = PromptBuilder(
            system_prompt="You are a data analysis assistant. Process the following data row.",
            field_order=field_order,
        )
        prompts = prompt_builder.build_batch_prompts(rows_reordered, task_desc)

        reuse_info = prompt_builder.estimate_prefix_reuse(rows_reordered, task_desc)
        yield event.plain_result(
            f"📐 KV Cache 复用率估算: {reuse_info['reuse_ratio'] * 100:.1f}%"
        )

        # 6. 批量处理
        yield event.plain_result(f"🚀 开始批量处理 {len(prompts)} 行...")

        provider_id = config.get("chat_provider_id", "")
        if not provider_id:
            # 使用默认 provider
            prov = self.context.get_using_provider(event.get_session_id())
            if prov is None:
                yield event.plain_result("❌ 未找到可用的 LLM Provider")
                return
            provider_id = prov.meta().id

        max_concurrency = config.get("max_concurrency", 5)
        max_retries = config.get("max_retries", 3)

        async def llm_call(prompt: str) -> str:
            resp = await self.context.llm_generate(
                chat_provider_id=provider_id,
                prompt=prompt,
            )
            return resp.completion_text or ""

        processor = BatchProcessor(
            llm_call_fn=llm_call,
            max_concurrency=max_concurrency,
            max_retries=max_retries,
        )

        completed = 0

        async def progress_callback(done: int, total: int, success: int) -> None:
            nonlocal completed
            if done - completed >= 10 or done == total:
                completed = done
                # 每 10 行或完成时更新进度
                # 注意: AstrBot 不支持中途更新消息，这里仅记录日志
                logger.info("进度: %d/%d (成功 %d)", done, total, success)

        result = await processor.process(
            prompts,
            row_data=rows_reordered,
            progress_callback=progress_callback,
        )

        # 7. 输出结果
        yield event.plain_result(result.to_summary())

        # 格式化输出
        output = format_results(
            result.results,
            fmt="markdown",
            fields=field_order,
            stats={
                "avg_prefix_len": prefix_stats["avg_prefix_len"],
                "field_order": field_order,
                "reuse_ratio": reuse_info["reuse_ratio"],
            },
        )

        # 截断过长输出
        if len(output) > 3000:
            output = output[:3000] + "\n\n... (输出过长，已截断)"

        yield event.plain_result(output)

    # ------------------------------------------------------------------
    # 命令: /table_tasks — 列出可用任务
    # ------------------------------------------------------------------

    @filter.command("table_tasks")
    async def list_tasks(self, event: AstrMessageEvent) -> None:
        """列出所有可用的分析任务模板。"""
        tasks = self.task_registry.list_tasks()
        lines = ["📋 可用任务模板:"]
        for t in tasks:
            lines.append(f"  • {t['name']} — {t['display_name']} ({t['category']})")
            lines.append(f"    {t['description']}")
        yield event.plain_result("\n".join(lines))

    # ------------------------------------------------------------------
    # 命令: /table_preview — 预览表格
    # ------------------------------------------------------------------

    @filter.command("table_preview")
    async def preview_table(self, event: AstrMessageEvent) -> None:
        """预览表格前 N 行。用法: /table_preview <文件路径> [行数]"""
        msg = event.get_message_str().strip()
        parts = msg.split(maxsplit=2)
        if len(parts) < 2:
            yield event.plain_result("用法: /table_preview <文件路径> [行数]")
            return

        file_path = parts[1]
        max_rows = 5
        if len(parts) >= 3:
            try:
                max_rows = int(parts[2])
            except ValueError:
                pass

        if not os.path.isfile(file_path):
            yield event.plain_result(f"❌ 文件不存在: {file_path}")
            return

        try:
            rows, fields, fmt = load_table(file_path, max_rows=max_rows)
        except Exception as e:
            yield event.plain_result(f"❌ 加载失败: {e}")
            return

        lines = [
            f"📂 {file_path} ({fmt})",
            f"共 {len(rows)} 行 × {len(fields)} 列",
            "",
        ]

        # Markdown 表头
        lines.append("| " + " | ".join(fields) + " |")
        lines.append("| " + " | ".join(["---"] * len(fields)) + " |")

        for row in rows:
            vals = []
            for f in fields:
                v = str(row.get(f, ""))
                if len(v) > 30:
                    v = v[:27] + "..."
                vals.append(v.replace("|", "\\|"))
            lines.append("| " + " | ".join(vals) + " |")

        yield event.plain_result("\n".join(lines))

    # ------------------------------------------------------------------
    # 辅助方法
    # ------------------------------------------------------------------

    def _get_config(self) -> dict[str, Any]:
        """获取插件配置。"""
        try:
            # AstrBot v4 配置获取方式
            return self.context.config.get("llm_table_analytics", {})
        except Exception:
            return {}

    def _parse_params(self, param_str: str) -> dict[str, Any]:
        """解析命令行参数。"""
        params: dict[str, Any] = {}
        parts = param_str.split("--")
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if "=" in part:
                key, val = part.split("=", 1)
                key = key.strip()
                val = val.strip()
                # 尝试解析为列表
                if "," in val:
                    params[key] = [v.strip() for v in val.split(",")]
                else:
                    params[key] = val
            else:
                params[part] = True
        return params
