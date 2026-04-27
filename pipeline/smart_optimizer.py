# -*- coding: utf-8 -*-
"""smart_optimizer.py — 智能优化引擎

整合所有优化组件，提供自适应的缓存优化策略：
1. 自动选择最优重排算法
2. 动态策略推荐
3. 缓存预热
4. 性能监控与反馈
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.advanced_reorder import AdvancedReorderer
from core.cache_predictor import CacheHitPredictor
from core.message_reorder import MessageReorderer
from core.prompt_builder import KVCachePromptBuilder
from core.prompt_optimizer import PrefixCacheWarmer, PromptStructureOptimizer

logger = logging.getLogger("kv_cache_optimizer.smart")


@dataclass
class SmartOptResult:
    """智能优化结果。"""

    original_messages: list[str] = field(default_factory=list)
    reordered_messages: list[str] = field(default_factory=list)
    order: list[int] = field(default_factory=list)
    optimized_prompts: list[str] = field(default_factory=list)
    strategy: str = ""
    algorithm: str = ""
    cache_estimate: dict[str, Any] = field(default_factory=dict)
    cache_report: str = ""
    recommendation: dict[str, Any] = field(default_factory=dict)
    warmup_prompts: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class SmartOptimizer:
    """智能缓存优化引擎。

    根据消息特征自动选择最优优化策略，并持续学习改进。
    """

    def __init__(
        self,
        metric: str = "token_prefix",
        system_prompt: str = "",
        max_context_tokens: int = 4000,
        history_file: str | None = None,
        enable_prediction: bool = True,
        enable_warmup: bool = True,
    ) -> None:
        """初始化智能优化引擎。

        Args:
            metric: 基础相似度度量
            system_prompt: 默认系统提示词
            max_context_tokens: 最大上下文 token 数
            history_file: 历史数据文件路径
            enable_prediction: 是否启用命中率预测
            enable_warmup: 是否启用缓存预热
        """
        self.metric = metric
        self.system_prompt = system_prompt
        self.max_context_tokens = max_context_tokens
        self.enable_prediction = enable_prediction
        self.enable_warmup = enable_warmup

        # 初始化各组件
        self.basic_reorderer = MessageReorderer(metric=metric)
        self.advanced_reorderer = AdvancedReorderer(metric=metric, use_semantic=True)
        self.prompt_builder = KVCachePromptBuilder(
            system_prompt=system_prompt,
            max_context_tokens=max_context_tokens,
            metric=metric,
        )
        self.structure_optimizer = PromptStructureOptimizer(system_prompt=system_prompt)

        if enable_prediction:
            history_path = history_file or str(
                Path.home() / ".cache" / "kv_optimizer_history.json"
            )
            self.predictor = CacheHitPredictor(history_file=history_path)
        else:
            self.predictor = None

        if enable_warmup:
            self.warmer = PrefixCacheWarmer()
        else:
            self.warmer = None

    def optimize(
        self,
        messages: list[str],
        system_prompt: str = "",
        task: str = "",
        strategy: str = "auto",
        algorithm: str = "auto",
    ) -> SmartOptResult:
        """执行智能优化。

        Args:
            messages: 消息列表
            system_prompt: 系统提示词
            task: 任务描述
            strategy: 重排策略（auto/greedy/cluster/sequential）
            algorithm: 算法选择（auto/basic/advanced）

        Returns:
            SmartOptResult 包含完整优化结果
        """
        if not messages:
            return SmartOptResult()

        sp = system_prompt or self.system_prompt
        n = len(messages)

        # 步骤 1: 结构优化（标准化 prompt 格式）
        structured_messages = self.structure_optimizer.optimize_batch_prompts(
            messages, task_type=task, system_prompt=sp
        )

        # 步骤 2: 策略推荐
        if strategy == "auto":
            strategy = self._recommend_strategy(structured_messages, sp)

        # 步骤 3: 算法选择
        if algorithm == "auto":
            algorithm = self._select_algorithm(n)

        logger.info(
            "智能优化 | 消息数=%d 策略=%s 算法=%s", n, strategy, algorithm
        )

        # 步骤 4: 执行重排
        if algorithm == "advanced" and n > 3:
            reordered, order, reorder_stats = self.advanced_reorderer.reorder(
                structured_messages, strategy="hierarchical", system_prompt=sp
            )
        else:
            reordered, order, reorder_stats = self.basic_reorderer.reorder(
                structured_messages, strategy=strategy
            )

        # 步骤 5: 构建优化后的 prompts
        optimized_prompts = self.prompt_builder.build_optimized_prompts(
            reordered, task_description=task
        )

        # 步骤 6: 压缩超长 prompt
        optimized_prompts = [
            self.structure_optimizer.compress_prompt(p, self.max_context_tokens)
            for p in optimized_prompts
        ]

        # 步骤 7: 估算缓存命中率
        cache_estimate = self.prompt_builder.estimate_cache_hit_rate(optimized_prompts)

        # 步骤 8: 生成报告
        cache_report = self.prompt_builder.build_cache_report(
            structured_messages, optimized_prompts
        )

        # 步骤 9: 缓存预热
        warmup_prompts = []
        if self.warmer and self.warmer.should_warmup(optimized_prompts):
            warmup_prompts = self.warmer.generate_warmup_prompts(optimized_prompts)
            self.warmer.mark_warmed(optimized_prompts)

        # 步骤 10: 构建推荐信息
        recommendation = {}
        if self.predictor:
            recommendation = self.predictor.recommend_strategy(structured_messages, sp)

        return SmartOptResult(
            original_messages=list(messages),
            reordered_messages=reordered,
            order=order,
            optimized_prompts=optimized_prompts,
            strategy=strategy,
            algorithm=algorithm,
            cache_estimate=cache_estimate,
            cache_report=cache_report,
            recommendation=recommendation,
            warmup_prompts=warmup_prompts,
            metadata={
                "message_count": n,
                "reorder_stats": reorder_stats,
                "used_semantic": algorithm == "advanced",
                "prediction_enabled": self.enable_prediction,
                "warmup_enabled": self.enable_warmup,
            },
        )

    def compare_all_strategies(
        self, messages: list[str], system_prompt: str = ""
    ) -> dict[str, Any]:
        """对比所有可用策略和算法。

        Returns:
            详细的对比结果
        """
        sp = system_prompt or self.system_prompt
        strategies = ["sequential", "greedy", "cluster"]
        algorithms = ["basic", "advanced"]

        results: dict[str, Any] = {}
        best_config = {"strategy": "", "algorithm": "", "hit_rate": 0.0}

        for strategy in strategies:
            for algorithm in algorithms:
                key = f"{strategy}_{algorithm}"
                try:
                    result = self.optimize(
                        messages,
                        system_prompt=sp,
                        strategy=strategy,
                        algorithm=algorithm,
                    )
                    hit_rate = result.cache_estimate.get("overall_hit_rate", 0.0)
                    results[key] = {
                        "strategy": strategy,
                        "algorithm": algorithm,
                        "hit_rate": hit_rate,
                        "avg_pair_rate": result.cache_estimate.get("avg_pair_rate", 0.0),
                        "total_shared_tokens": sum(
                            result.cache_estimate.get("per_pair_rates", [])
                        ),
                    }

                    if hit_rate > best_config["hit_rate"]:
                        best_config = {
                            "strategy": strategy,
                            "algorithm": algorithm,
                            "hit_rate": hit_rate,
                        }
                except Exception as e:
                    logger.warning("对比 %s 失败: %s", key, e)
                    results[key] = {"error": str(e)}

        return {
            "comparisons": results,
            "best_config": best_config,
            "recommendation": f"推荐配置: {best_config['strategy']} + {best_config['algorithm']} "
            f"(预估命中率: {best_config['hit_rate']:.2%})",
        }

    def record_feedback(
        self,
        strategy: str,
        estimated_rate: float,
        actual_rate: float,
        messages: list[str],
    ) -> None:
        """记录实际性能反馈，用于改进预测模型。

        Args:
            strategy: 使用的策略
            estimated_rate: 估计的命中率
            actual_rate: 实际的命中率
            messages: 消息列表
        """
        if self.predictor:
            self.predictor.record_actual_hit_rate(
                strategy=strategy,
                estimated_rate=estimated_rate,
                actual_rate=actual_rate,
                messages=messages,
            )
            logger.info(
                "记录反馈 | 策略=%s 估计=%.2f%% 实际=%.2f%% 误差=%.2f%%",
                strategy,
                estimated_rate * 100,
                actual_rate * 100,
                abs(estimated_rate - actual_rate) * 100,
            )

    def get_statistics(self) -> dict[str, Any]:
        """获取优化器统计信息。"""
        stats = {
            "config": {
                "metric": self.metric,
                "max_context_tokens": self.max_context_tokens,
                "enable_prediction": self.enable_prediction,
                "enable_warmup": self.enable_warmup,
            },
        }

        if self.predictor:
            stats["prediction"] = self.predictor.get_statistics()

        if self.warmer:
            stats["warmup"] = {
                "warmed_prefixes_count": len(self.warmer.warmed_prefixes),
            }

        return stats

    def _recommend_strategy(self, messages: list[str], system_prompt: str) -> str:
        """推荐最优策略。"""
        if not self.predictor:
            return "greedy"

        try:
            recommendation = self.predictor.recommend_strategy(messages, system_prompt)
            return recommendation.get("recommended_strategy", "greedy")
        except Exception as e:
            logger.warning("策略推荐失败: %s", e)
            return "greedy"

    def _select_algorithm(self, message_count: int) -> str:
        """选择最优算法。"""
        if message_count <= 5:
            return "basic"  # 小数据量基础算法足够
        elif message_count <= 15:
            return "advanced"  # 中等数据量用高级算法
        else:
            return "advanced"  # 大数据量必须用高级算法
