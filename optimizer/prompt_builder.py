# -*- coding: utf-8 -*-
"""prompt_builder.py — KV Cache 感知的 Prompt 构建

设计原则（论文核心策略）：
1. System Prompt 最前面 → 所有请求共享最大公共前缀
2. 字段名/标签第二层 → 结构化前缀复用
3. 动态行数据放在最后 → 每条请求唯一变化的部分最小化
4. 批量模板 → 共享相同 system + field header，逐行变化
"""

from __future__ import annotations

from typing import Any


class PromptBuilder:
    """KV Cache 感知的 Prompt 构建器。

    目标：让连续的 LLM 请求之间共享尽可能长的 token 前缀，
    以最大化推理引擎（如 vLLM / SGLang）的 KV Cache 复用。
    """

    def __init__(
        self,
        system_prompt: str = "",
        field_order: list[str] | None = None,
        max_tokens_per_row: int = 2000,
    ) -> None:
        self.system_prompt = system_prompt
        self.field_order = field_order or []
        self.max_tokens_per_row = max_tokens_per_row

    # ------------------------------------------------------------------
    # 单行 prompt
    # ------------------------------------------------------------------

    def build_single_prompt(
        self,
        row: dict[str, Any],
        task_description: str,
    ) -> str:
        """为单行数据构建 prompt。

        结构:
            [System Prompt]
            Task: {task_description}
            Data:
            {field1}: {value1}
            {field2}: {value2}
            ...
            Answer:
        """
        parts: list[str] = []

        # 第一层: System Prompt（所有请求共享）
        if self.system_prompt:
            parts.append(self.system_prompt)

        # 第二层: 任务描述（同一批次共享）
        parts.append(f"Task: {task_description}")
        parts.append("Data:")

        # 第三层: 行数据（每行唯一）
        for field in self.field_order:
            if field in row:
                val = str(row[field])
                # 截断过长值
                if len(val) > self.max_tokens_per_row:
                    val = val[: self.max_tokens_per_row] + "..."
                parts.append(f"  {field}: {val}")

        parts.append("Answer:")
        return "\n".join(parts)

    # ------------------------------------------------------------------
    # 批量 prompt — 最小化相邻请求差异
    # ------------------------------------------------------------------

    def build_batch_prompts(
        self,
        rows: list[dict[str, Any]],
        task_description: str,
    ) -> list[str]:
        """为批量行构建 prompt 列表。

        关键：所有 prompt 共享相同的前缀结构（system + task + field headers），
        只有最后的数据部分逐行变化，最大化 KV Cache 复用。

        Args:
            rows: 已排序的行数据列表
            task_description: 任务描述

        Returns:
            prompt 列表，保持顺序
        """
        return [self.build_single_prompt(row, task_description) for row in rows]

    def build_shared_prefix(self, task_description: str) -> str:
        """提取所有请求共享的前缀部分。

        Returns:
            共享前缀文本（不包含行数据）
        """
        parts: list[str] = []
        if self.system_prompt:
            parts.append(self.system_prompt)
        parts.append(f"Task: {task_description}")
        parts.append("Data:")
        # 字段名作为结构化前缀
        for field in self.field_order:
            parts.append(f"  {field}:")
        return "\n".join(parts)

    def estimate_prefix_reuse(
        self,
        rows: list[dict[str, Any]],
        task_description: str,
    ) -> dict[str, Any]:
        """估算 KV Cache 复用率。

        Returns:
            {
                "shared_prefix_length": 共享前缀 token 估算,
                "total_prompt_tokens": 总 prompt token 估算,
                "reuse_ratio": 复用率 (0~1)
            }
        """
        if not rows:
            return {
                "shared_prefix_length": 0,
                "total_prompt_tokens": 0,
                "reuse_ratio": 0.0,
            }

        shared_prefix = self.build_shared_prefix(task_description)
        shared_len = len(shared_prefix.split())

        prompts = self.build_batch_prompts(rows, task_description)
        total_tokens = sum(len(p.split()) for p in prompts)
        total_shared = shared_len * len(prompts)

        reuse_ratio = total_shared / total_tokens if total_tokens > 0 else 0.0

        return {
            "shared_prefix_length": shared_len,
            "total_prompt_tokens": total_tokens,
            "reuse_ratio": round(reuse_ratio, 4),
        }

    # ------------------------------------------------------------------
    # 任务模板 prompt
    # ------------------------------------------------------------------

    def build_classification_prompt(
        self, row: dict[str, Any], categories: list[str]
    ) -> str:
        """构建分类任务 prompt。"""
        task = f"Classify the following data into one of: {', '.join(categories)}. Respond with ONLY the category name."
        return self.build_single_prompt(row, task)

    def build_extraction_prompt(
        self, row: dict[str, Any], extract_fields: list[str]
    ) -> str:
        """构建实体/信息提取 prompt。"""
        task = f"Extract the following information from the data: {', '.join(extract_fields)}. Respond in JSON format."
        return self.build_single_prompt(row, task)

    def build_sentiment_prompt(self, row: dict[str, Any], text_field: str) -> str:
        """构建情感分析 prompt。"""
        task = f"Analyze the sentiment of the '{text_field}' field. Respond with one of: positive, negative, neutral."
        return self.build_single_prompt(row, task)

    def build_translation_prompt(
        self, row: dict[str, Any], text_field: str, target_lang: str = "English"
    ) -> str:
        """构建翻译任务 prompt。"""
        task = f"Translate the '{text_field}' field to {target_lang}. Respond with ONLY the translation."
        return self.build_single_prompt(row, task)

    def build_summarization_prompt(self, row: dict[str, Any], text_field: str) -> str:
        """构建摘要任务 prompt。"""
        task = f"Summarize the '{text_field}' field in one sentence."
        return self.build_single_prompt(row, task)

    def build_custom_prompt(self, row: dict[str, Any], user_prompt: str) -> str:
        """构建自定义任务 prompt。"""
        return self.build_single_prompt(row, user_prompt)
