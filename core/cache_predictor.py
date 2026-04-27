# -*- coding: utf-8 -*-
"""cache_predictor.py — KV Cache 命中率预测器

基于历史数据统计和机器学习启发式方法，预测不同重排策略的实际缓存命中率，
并动态选择最优策略。
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .similarity import tokenize, token_prefix_length

logger = logging.getLogger("kv_cache_optimizer.predictor")


@dataclass
class CacheHitRecord:
    """单次缓存命中记录。"""

    timestamp: float
    strategy: str
    estimated_hit_rate: float
    actual_hit_rate: float
    message_count: int
    avg_prefix_len: float
    total_tokens: int


@dataclass
class StrategyPerformance:
    """策略性能统计。"""

    strategy: str
    total_calls: int = 0
    total_estimated: float = 0.0
    total_actual: float = 0.0
    avg_error: float = 0.0  # 估计误差
    last_used: float = 0.0

    @property
    def avg_estimated(self) -> float:
        return self.total_estimated / self.total_calls if self.total_calls > 0 else 0.0

    @property
    def avg_actual(self) -> float:
        return self.total_actual / self.total_calls if self.total_calls > 0 else 0.0

    @property
    def reliability(self) -> float:
        """策略可靠性分数（0~1），基于历史准确性。"""
        if self.total_calls < 5:
            return 0.5  # 数据不足，中性值
        # 误差越小越可靠
        return max(0.0, 1.0 - self.avg_error)


class CacheHitPredictor:
    """KV Cache 命中率预测器。

    功能：
    1. 基于消息特征预测不同策略的缓存命中率
    2. 维护历史性能数据，动态校正预测模型
    3. 推荐最优重排策略
    """

    def __init__(
        self,
        history_file: str | None = None,
        learning_rate: float = 0.3,
    ) -> None:
        """初始化预测器。

        Args:
            history_file: 历史数据保存路径
            learning_rate: 预测校正学习率
        """
        self.learning_rate = learning_rate
        self.history_file = history_file
        self.records: list[CacheHitRecord] = []
        self.strategy_stats: dict[str, StrategyPerformance] = {}

        if history_file:
            self._load_history()

    def predict_hit_rate(
        self,
        messages: list[str],
        strategy: str,
        system_prompt: str = "",
    ) -> dict[str, Any]:
        """预测指定策略的缓存命中率。

        基于消息特征和策略历史表现进行预测。

        Args:
            messages: 消息列表
            strategy: 重排策略
            system_prompt: 系统提示词

        Returns:
            预测结果字典
        """
        # 基础特征
        features = self._extract_features(messages, system_prompt)

        # 基础预测（基于消息特征）
        base_prediction = self._base_prediction(features, strategy)

        # 策略校正（基于历史表现）
        strategy_correction = self._strategy_correction(strategy)

        # 综合预测
        predicted_rate = base_prediction * strategy_correction

        # 置信度
        confidence = self._calculate_confidence(features, strategy)

        return {
            "predicted_hit_rate": round(predicted_rate, 4),
            "confidence": round(confidence, 4),
            "features": features,
            "strategy_correction": round(strategy_correction, 4),
            "base_prediction": round(base_prediction, 4),
        }

    def recommend_strategy(
        self,
        messages: list[str],
        system_prompt: str = "",
        strategies: list[str] | None = None,
    ) -> dict[str, Any]:
        """推荐最优重排策略。

        Args:
            messages: 消息列表
            system_prompt: 系统提示词
            strategies: 可选策略列表

        Returns:
            推荐结果字典
        """
        strategies = strategies or ["greedy", "cluster", "sequential"]

        predictions = {}
        for strategy in strategies:
            pred = self.predict_hit_rate(messages, strategy, system_prompt)
            predictions[strategy] = pred

        # 选择预测命中率最高的策略
        best_strategy = max(
            predictions,
            key=lambda s: predictions[s]["predicted_hit_rate"]
            * predictions[s]["confidence"],
        )

        return {
            "recommended_strategy": best_strategy,
            "predictions": predictions,
            "reason": self._generate_recommendation_reason(
                best_strategy, predictions[best_strategy]
            ),
        }

    def record_actual_hit_rate(
        self,
        strategy: str,
        estimated_rate: float,
        actual_rate: float,
        messages: list[str],
    ) -> None:
        """记录实际缓存命中率，用于校正预测模型。

        Args:
            strategy: 使用的策略
            estimated_rate: 估计的命中率
            actual_rate: 实际的命中率
            messages: 消息列表
        """
        record = CacheHitRecord(
            timestamp=time.time(),
            strategy=strategy,
            estimated_hit_rate=estimated_rate,
            actual_hit_rate=actual_rate,
            message_count=len(messages),
            avg_prefix_len=self._compute_avg_prefix_len(messages),
            total_tokens=sum(len(tokenize(m)) for m in messages),
        )

        self.records.append(record)

        # 更新策略统计
        if strategy not in self.strategy_stats:
            self.strategy_stats[strategy] = StrategyPerformance(strategy=strategy)

        stats = self.strategy_stats[strategy]
        stats.total_calls += 1
        stats.total_estimated += estimated_rate
        stats.total_actual += actual_rate

        # 更新平均误差
        error = abs(estimated_rate - actual_rate)
        stats.avg_error = (
            stats.avg_error * (1 - self.learning_rate) + error * self.learning_rate
        )
        stats.last_used = time.time()

        # 保存历史
        if self.history_file:
            self._save_history()

    def _extract_features(
        self, messages: list[str], system_prompt: str
    ) -> dict[str, Any]:
        """提取消息列表的特征。"""
        n = len(messages)
        tokenized = [tokenize(m) for m in messages]
        token_counts = [len(t) for t in tokenized]

        # 计算所有对的平均前缀共享
        total_prefix = 0
        pair_count = 0
        for i in range(n):
            for j in range(i + 1, n):
                total_prefix += token_prefix_length(tokenized[i], tokenized[j])
                pair_count += 1

        avg_prefix = total_prefix / pair_count if pair_count > 0 else 0

        # 系统提示词长度
        sys_tokens = len(tokenize(system_prompt)) if system_prompt else 0

        # 消息长度方差（方差大表示消息异构性强）
        if token_counts:
            avg_len = sum(token_counts) / len(token_counts)
            variance = sum((c - avg_len) ** 2 for c in token_counts) / len(token_counts)
        else:
            avg_len = 0
            variance = 0

        return {
            "message_count": n,
            "avg_token_count": avg_len,
            "token_variance": variance,
            "avg_pair_prefix": avg_prefix,
            "system_prompt_tokens": sys_tokens,
            "has_system_prompt": bool(system_prompt),
        }

    def _base_prediction(self, features: dict[str, Any], strategy: str) -> float:
        """基于特征的基准预测。"""
        n = features["message_count"]
        avg_prefix = features["avg_pair_prefix"]
        variance = features["token_variance"]
        has_sys = features["has_system_prompt"]

        # 基础命中率：基于平均前缀共享
        base_rate = min(avg_prefix / 50, 0.9)  # 归一化，上限 90%

        # 策略调整
        if strategy == "greedy":
            # 贪心策略在消息数量适中时表现好
            if 5 <= n <= 30:
                base_rate *= 1.15
            elif n > 50:
                base_rate *= 0.9
        elif strategy == "cluster":
            # 聚类策略在消息异构性强时表现好
            if variance > 100:
                base_rate *= 1.2
            elif n < 10:
                base_rate *= 0.9
        elif strategy == "sequential":
            # 顺序策略通常最差，除非消息已经是按相似度排序的
            base_rate *= 0.7

        # 系统提示词加成（所有消息共享系统提示词前缀）
        if has_sys:
            base_rate = min(base_rate + 0.1, 0.95)

        return min(base_rate, 1.0)

    def _strategy_correction(self, strategy: str) -> float:
        """基于历史表现的策略校正因子。"""
        if strategy not in self.strategy_stats:
            return 1.0

        stats = self.strategy_stats[strategy]
        if stats.total_calls < 3:
            return 1.0

        # 如果历史实际表现优于估计，提升预测
        if stats.avg_actual > stats.avg_estimated:
            return 1.0 + (stats.avg_actual - stats.avg_estimated) * 0.5
        else:
            return 1.0 - (stats.avg_estimated - stats.avg_actual) * 0.3

    def _calculate_confidence(
        self, features: dict[str, Any], strategy: str
    ) -> float:
        """计算预测置信度。"""
        confidence = 0.5

        # 数据量越大置信度越高
        n = features["message_count"]
        if n >= 10:
            confidence += 0.2
        if n >= 20:
            confidence += 0.1

        # 历史数据越多置信度越高
        if strategy in self.strategy_stats:
            stats = self.strategy_stats[strategy]
            if stats.total_calls >= 10:
                confidence += 0.2

        return min(confidence, 1.0)

    def _compute_avg_prefix_len(self, messages: list[str]) -> float:
        """计算消息列表的平均前缀共享长度。"""
        n = len(messages)
        if n <= 1:
            return 0.0

        tokenized = [tokenize(m) for m in messages]
        total = 0
        count = 0
        for i in range(n - 1):
            total += token_prefix_length(tokenized[i], tokenized[i + 1])
            count += 1

        return total / count if count > 0 else 0.0

    def _generate_recommendation_reason(
        self, strategy: str, prediction: dict[str, Any]
    ) -> str:
        """生成策略推荐理由。"""
        reasons = {
            "greedy": "贪心策略在消息数量适中时通常表现最佳，能最大化相邻消息的前缀共享",
            "cluster": "聚类策略适合消息异构性强的场景，能将相似消息分组优化",
            "sequential": "顺序策略适合消息已经按相似度排列的场景",
        }

        base_reason = reasons.get(strategy, "")
        confidence = prediction["confidence"]

        if confidence > 0.8:
            confidence_desc = "高置信度"
        elif confidence > 0.6:
            confidence_desc = "中等置信度"
        else:
            confidence_desc = "低置信度（建议收集更多历史数据）"

        return f"{base_reason}。预测命中率: {prediction['predicted_hit_rate']:.2%}（{confidence_desc}）"

    def _load_history(self) -> None:
        """从文件加载历史数据。"""
        try:
            path = Path(self.history_file)
            if not path.exists():
                return

            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)

            for record_data in data.get("records", []):
                record = CacheHitRecord(**record_data)
                self.records.append(record)

            for strategy, stats_data in data.get("strategy_stats", {}).items():
                self.strategy_stats[strategy] = StrategyPerformance(**stats_data)

            logger.info(
                "加载 %d 条历史记录，%d 个策略统计",
                len(self.records),
                len(self.strategy_stats),
            )
        except Exception as e:
            logger.warning("加载历史数据失败: %s", e)

    def _save_history(self) -> None:
        """保存历史数据到文件。"""
        try:
            path = Path(self.history_file)
            path.parent.mkdir(parents=True, exist_ok=True)

            data = {
                "records": [
                    {
                        "timestamp": r.timestamp,
                        "strategy": r.strategy,
                        "estimated_hit_rate": r.estimated_hit_rate,
                        "actual_hit_rate": r.actual_hit_rate,
                        "message_count": r.message_count,
                        "avg_prefix_len": r.avg_prefix_len,
                        "total_tokens": r.total_tokens,
                    }
                    for r in self.records[-1000:]  # 只保留最近 1000 条
                ],
                "strategy_stats": {
                    name: {
                        "strategy": s.strategy,
                        "total_calls": s.total_calls,
                        "total_estimated": s.total_estimated,
                        "total_actual": s.total_actual,
                        "avg_error": s.avg_error,
                        "last_used": s.last_used,
                    }
                    for name, s in self.strategy_stats.items()
                },
            }

            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning("保存历史数据失败: %s", e)

    def get_statistics(self) -> dict[str, Any]:
        """获取预测器统计信息。"""
        return {
            "total_records": len(self.records),
            "strategy_stats": {
                name: {
                    "total_calls": s.total_calls,
                    "avg_estimated": s.avg_estimated,
                    "avg_actual": s.avg_actual,
                    "reliability": s.reliability,
                }
                for name, s in self.strategy_stats.items()
            },
        }
