# -*- coding: utf-8 -*-
"""cache_optimizer.py — KV Cache 优化引擎

将消息重排 + Prompt 构建 + 统计分析串联起来的核心编排模块。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.message_reorder import MessageReorderer
from core.prompt_builder import KVCachePromptBuilder


@dataclass
class CacheOptResult:
    """缓存优化结果。"""

    original_messages: list[str] = field(default_factory=list)
    reordered_messages: list[str] = field(default_factory=list)
    order: list[int] = field(default_factory=list)
    optimized_prompts: list[str] = field(default_factory=list)
    reorder_stats: dict[str, Any] = field(default_factory=dict)
    cache_estimate: dict[str, Any] = field(default_factory=dict)
    cache_report: str = ""
    strategy: str = "greedy"


class CacheOptimizer:
    """KV Cache 优化引擎。

    将消息重排 + Prompt 构建 + 批处理串联起来，
    提供一站式优化接口。
    """

    def __init__(
        self,
        metric: str = "token_prefix",
        strategy: str = "greedy",
        system_prompt: str = "",
        max_context_tokens: int = 4000,
    ) -> None:
        """初始化缓存优化引擎。

        Args:
            metric: 相似度度量（token_prefix / jaccard / edit_distance）
            strategy: 默认排序策略（greedy / cluster / sequential）
            system_prompt: 默认系统提示词
            max_context_tokens: 最大上下文 token 数
        """
        self.metric = metric
        self.default_strategy = strategy
        self.reorderer = MessageReorderer(metric=metric)
        self.builder = KVCachePromptBuilder(
            system_prompt=system_prompt,
            max_context_tokens=max_context_tokens,
            metric=metric,
        )

    def optimize(
        self,
        messages: list[str],
        system_prompt: str = "",
        task: str = "",
        strategy: str = "",
    ) -> CacheOptResult:
        """完整优化流程。

        Args:
            messages: 待优化的消息列表
            system_prompt: 系统提示词（覆盖默认值）
            task: 任务描述
            strategy: 排序策略（覆盖默认值）

        Returns:
            CacheOptResult 包含完整的优化结果
        """
        if not messages:
            return CacheOptResult()

        # 确定策略
        used_strategy = strategy or self.default_strategy

        # 临时覆盖系统提示词
        original_sp = self.builder.system_prompt
        if system_prompt:
            self.builder.system_prompt = system_prompt

        try:
            # 步骤 1: 消息重排
            reordered, order, reorder_stats = self.reorderer.reorder(
                messages, strategy=used_strategy
            )

            # 步骤 2: 构建优化后的 prompts
            optimized_prompts = self.builder.build_optimized_prompts(
                reordered, task_description=task
            )

            # 步骤 3: 估算缓存命中率
            cache_estimate = self.builder.estimate_cache_hit_rate(optimized_prompts)

            # 步骤 4: 生成报告
            cache_report = self.builder.build_cache_report(messages, optimized_prompts)

            return CacheOptResult(
                original_messages=list(messages),
                reordered_messages=reordered,
                order=order,
                optimized_prompts=optimized_prompts,
                reorder_stats=reorder_stats,
                cache_estimate=cache_estimate,
                cache_report=cache_report,
                strategy=used_strategy,
            )
        finally:
            self.builder.system_prompt = original_sp

    def compare_strategies(
        self,
        messages: list[str],
        system_prompt: str = "",
    ) -> dict[str, Any]:
        """对比不同排序策略的缓存命中率。

        Args:
            messages: 消息列表
            system_prompt: 系统提示词

        Returns:
            各策略的缓存命中率对比字典
        """
        strategies = ["sequential", "greedy", "cluster"]
        results: dict[str, dict[str, Any]] = {}

        for strategy in strategies:
            result = self.optimize(
                messages, system_prompt=system_prompt, strategy=strategy
            )
            results[strategy] = {
                "hit_rate": result.cache_estimate.get("overall_hit_rate", 0.0),
                "avg_pair_rate": result.cache_estimate.get("avg_pair_rate", 0.0),
                "total_shared_tokens": result.reorder_stats.get(
                    "total_shared_tokens", 0
                ),
                "avg_prefix_len": result.reorder_stats.get("avg_prefix_len", 0.0),
            }

        # 找出最佳策略
        best_strategy = max(results, key=lambda k: results[k]["hit_rate"])

        return {
            "strategies": results,
            "best_strategy": best_strategy,
            "best_hit_rate": results[best_strategy]["hit_rate"],
        }
