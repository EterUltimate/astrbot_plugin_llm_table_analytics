# -*- coding: utf-8 -*-
"""prompt_builder.py — KV Cache 感知的 Prompt 构建器

基于 MLSys 2025 论文的核心策略:
1. 共享前缀最大化：System Prompt + 共享 Context 放最前面
2. 消息按相似度排序：相邻消息共享最长 token 前缀
3. 模板化结构：固定结构部分居中，动态内容最小化
"""

from __future__ import annotations

from typing import Any

from .message_reorder import MessageReorderer
from .similarity import tokenize, token_prefix_length


class KVCachePromptBuilder:
    """KV Cache 感知的 Prompt 构建器。

    核心策略（论文）：
    1. 共享前缀最大化：System Prompt + 共享 Context 放最前面
    2. 消息按相似度排序：相邻消息共享最长 token 前缀
    3. 模板化结构：固定结构部分居中，动态内容最小化
    """

    def __init__(
        self,
        system_prompt: str = "",
        max_context_tokens: int = 4000,
        metric: str = "token_prefix",
    ) -> None:
        """初始化 Prompt 构建器。

        Args:
            system_prompt: 系统提示词，会作为所有 prompt 的共享前缀
            max_context_tokens: 单条 prompt 的最大 token 数
            metric: 消息排序使用的相似度度量
        """
        self.system_prompt = system_prompt
        self.max_context_tokens = max_context_tokens
        self.reorderer = MessageReorderer(metric=metric)

    def build_optimized_prompts(
        self,
        messages: list[str],
        task_description: str = "",
    ) -> list[str]:
        """构建优化后的 prompt 列表。

        流程:
        1. 对消息进行重排以最大化前缀共享
        2. 将 system_prompt + task_description 作为共享前缀
        3. 为每条消息构建完整 prompt

        Args:
            messages: 消息列表
            task_description: 任务描述（可选，会加入共享前缀）

        Returns:
            优化后的 prompt 列表
        """
        # 重排消息
        reordered, _order, _stats = self.reorderer.reorder(messages)

        # 构建共享前缀
        shared_parts: list[str] = []
        if self.system_prompt:
            shared_parts.append(f"[System]\n{self.system_prompt}")
        if task_description:
            shared_parts.append(f"[Task]\n{task_description}")

        shared_prefix = "\n\n".join(shared_parts)

        # 为每条消息构建 prompt
        prompts: list[str] = []
        for msg in reordered:
            if shared_prefix:
                prompt = f"{shared_prefix}\n\n[Input]\n{msg}"
            else:
                prompt = msg
            prompts.append(prompt)

        return prompts

    def inject_shared_context(self, messages: list[str], context: str) -> list[str]:
        """将共享上下文注入所有消息前面。

        Args:
            messages: 原始消息列表
            context: 要注入的共享上下文

        Returns:
            注入共享上下文后的消息列表
        """
        return [f"[Context]\n{context}\n\n{msg}" for msg in messages]

    def estimate_cache_hit_rate(self, prompts: list[str]) -> dict[str, Any]:
        """估算 KV Cache 命中率。

        通过计算相邻 prompt 间的 token 前缀共享比例来估算。
        在推理引擎中，共享前缀部分可以复用 KV Cache，
        避免重复计算。

        Args:
            prompts: prompt 列表（应已按优化顺序排列）

        Returns:
            包含缓存命中率估算的字典:
            - overall_hit_rate: 总体命中率 (共享 token / 总 token)
            - per_pair_rates: 相邻对的命中率列表
            - avg_pair_rate: 平均相邻对命中率
            - best_pair_rate: 最佳相邻对命中率
            - worst_pair_rate: 最差相邻对命中率
        """
        if len(prompts) <= 1:
            return {
                "overall_hit_rate": 0.0,
                "per_pair_rates": [],
                "avg_pair_rate": 0.0,
                "best_pair_rate": 0.0,
                "worst_pair_rate": 0.0,
            }

        tokenized = [tokenize(p) for p in prompts]
        total_tokens = sum(len(t) for t in tokenized)

        shared_total = 0
        pair_rates: list[float] = []

        for k in range(len(tokenized) - 1):
            prefix_len = token_prefix_length(tokenized[k], tokenized[k + 1])
            shared_total += prefix_len
            # 该对的命中率 = 共享 token / 当前 prompt 总 token
            rate = prefix_len / len(tokenized[k + 1]) if tokenized[k + 1] else 0.0
            pair_rates.append(round(rate, 4))

        overall = shared_total / total_tokens if total_tokens > 0 else 0.0

        return {
            "overall_hit_rate": round(overall, 4),
            "per_pair_rates": pair_rates,
            "avg_pair_rate": round(sum(pair_rates) / len(pair_rates), 4)
            if pair_rates
            else 0.0,
            "best_pair_rate": max(pair_rates) if pair_rates else 0.0,
            "worst_pair_rate": min(pair_rates) if pair_rates else 0.0,
        }

    def build_cache_report(
        self,
        original_messages: list[str],
        optimized_prompts: list[str],
    ) -> str:
        """生成缓存优化报告。

        Args:
            original_messages: 原始消息列表
            optimized_prompts: 优化后的 prompt 列表

        Returns:
            格式化的缓存优化报告字符串
        """
        # 原始顺序的缓存命中率
        original_prompts = []
        for msg in original_messages:
            if self.system_prompt:
                p = f"[System]\n{self.system_prompt}\n\n[Input]\n{msg}"
            else:
                p = msg
            original_prompts.append(p)

        original_cache = self.estimate_cache_hit_rate(original_prompts)
        optimized_cache = self.estimate_cache_hit_rate(optimized_prompts)

        # 构建报告
        lines: list[str] = []
        lines.append("═" * 50)
        lines.append("  KV Cache 优化报告")
        lines.append("═" * 50)

        lines.append("")
        lines.append(f"📊 消息数量: {len(original_messages)}")
        lines.append(
            f"📝 总 token 数: {sum(len(tokenize(p)) for p in optimized_prompts)}"
        )

        lines.append("")
        lines.append("── 原始顺序 ──")
        lines.append(f"  整体命中率: {original_cache['overall_hit_rate']:.2%}")
        lines.append(f"  平均相邻命中率: {original_cache['avg_pair_rate']:.2%}")
        lines.append(f"  最佳相邻命中率: {original_cache['best_pair_rate']:.2%}")
        lines.append(f"  最差相邻命中率: {original_cache['worst_pair_rate']:.2%}")

        lines.append("")
        lines.append("── 优化后 ──")
        lines.append(f"  整体命中率: {optimized_cache['overall_hit_rate']:.2%}")
        lines.append(f"  平均相邻命中率: {optimized_cache['avg_pair_rate']:.2%}")
        lines.append(f"  最佳相邻命中率: {optimized_cache['best_pair_rate']:.2%}")
        lines.append(f"  最差相邻命中率: {optimized_cache['worst_pair_rate']:.2%}")

        # 计算提升
        improvement = (
            optimized_cache["overall_hit_rate"] - original_cache["overall_hit_rate"]
        )
        if original_cache["overall_hit_rate"] > 0:
            rel_improvement = improvement / original_cache["overall_hit_rate"]
            lines.append("")
            lines.append("── 提升幅度 ──")
            lines.append(f"  绝对提升: +{improvement:.4f} ({improvement:.2%})")
            lines.append(f"  相对提升: +{rel_improvement:.2%}")
        elif improvement > 0:
            lines.append("")
            lines.append("── 提升幅度 ──")
            lines.append(f"  绝对提升: +{improvement:.4f}")
        else:
            lines.append("")
            lines.append("── 提升幅度 ──")
            lines.append("  无明显提升")

        lines.append("")
        lines.append("═" * 50)
        return "\n".join(lines)
