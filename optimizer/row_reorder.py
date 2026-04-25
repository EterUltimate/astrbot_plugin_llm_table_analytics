# -*- coding: utf-8 -*-
"""row_reorder.py — 行排序算法（论文核心）

实现 Incremental Prefix Sharing 策略：
贪心选择与已排序序列末尾最相似的未排序行，
最大化相邻行之间的 token 公共前缀，从而最大化 KV Cache 复用。
"""

from __future__ import annotations

import random
from typing import Callable, List, Sequence

from .similarity import get_similarity_fn, tokenize, token_prefix_length


class RowReorderer:
    """表格行重排器。

    通过贪心算法将相似的行排列在一起，最大化连续请求间的
    KV Cache 前缀复用。
    """

    def __init__(
        self,
        metric: str = "jaccard",
        seed: int | None = 42,
    ) -> None:
        """初始化行重排器。

        Args:
            metric: 相似度度量名称 (jaccard / token_prefix / edit_distance)
            seed: 随机种子，用于打破相似度并列
        """
        self.similarity_fn: Callable[[str, str], float] = get_similarity_fn(metric)
        self.rng = random.Random(seed)

    def _row_to_text(
        self, row: dict[str, str], field_order: Sequence[str] | None = None
    ) -> str:
        """将一行数据序列化为文本。"""
        fields = field_order or list(row.keys())
        parts = [f"{f}: {row.get(f, '')}" for f in fields if f in row]
        return " | ".join(parts)

    def _row_to_tokens(
        self, row: dict[str, str], field_order: Sequence[str] | None = None
    ) -> List[str]:
        """将一行数据序列化为 token 列表。"""
        return tokenize(self._row_to_text(row, field_order))

    def greedy_reorder(
        self,
        rows: List[dict[str, str]],
        field_order: Sequence[str] | None = None,
    ) -> List[int]:
        """贪心行排序，返回重排后的行索引。

        算法:
        1. 随机选择起始行
        2. 每次从未排序行中选择与当前末尾行最相似的行
        3. 重复直到所有行都被排序

        Args:
            rows: 表格数据行列表，每行为 {字段名: 值}
            field_order: 字段顺序（可选，与字段排序配合）

        Returns:
            重排后的行索引列表
        """
        if not rows:
            return []
        if len(rows) == 1:
            return [0]

        n = len(rows)
        remaining = set(range(n))
        ordered: List[int] = []

        # 预计算文本
        row_texts = [self._row_to_text(row, field_order) for row in rows]

        # 随机选择起始行
        start = self.rng.choice(list(remaining))
        remaining.remove(start)
        ordered.append(start)

        last_text = row_texts[start]

        while remaining:
            best_idx = -1
            best_score = -1.0

            candidates = list(remaining)
            # 对大数据集采样加速
            if len(candidates) > 200:
                sample = self.rng.sample(candidates, 200)
            else:
                sample = candidates

            for idx in sample:
                score = self.similarity_fn(last_text, row_texts[idx])
                if score > best_score or (
                    score == best_score and self.rng.random() < 0.5
                ):
                    best_score = score
                    best_idx = idx

            ordered.append(best_idx)
            remaining.remove(best_idx)
            last_text = row_texts[best_idx]

        return ordered

    def compute_prefix_stats(
        self,
        rows: List[dict[str, str]],
        order: List[int],
        field_order: Sequence[str] | None = None,
    ) -> dict:
        """计算重排后的 KV Cache 前缀统计。

        Args:
            rows: 原始行数据
            order: 重排后的索引
            field_order: 字段顺序

        Returns:
            包含平均前缀长度、总前缀 token 数等统计
        """
        if len(order) <= 1:
            return {"avg_prefix_len": 0, "total_prefix_tokens": 0, "rows": len(order)}

        tokens_list = [self._row_to_tokens(rows[i], field_order) for i in order]
        total_prefix = 0
        for i in range(1, len(tokens_list)):
            total_prefix += token_prefix_length(tokens_list[i - 1], tokens_list[i])

        return {
            "avg_prefix_len": round(total_prefix / (len(order) - 1), 2),
            "total_prefix_tokens": total_prefix,
            "rows": len(order),
        }

    def reorder(
        self,
        rows: List[dict[str, str]],
        field_order: Sequence[str] | None = None,
    ) -> tuple[List[dict[str, str]], List[int], dict]:
        """完整重排流程：排序 + 统计。

        Returns:
            (重排后的行, 索引, 前缀统计)
        """
        order = self.greedy_reorder(rows, field_order)
        reordered = [rows[i] for i in order]
        stats = self.compute_prefix_stats(rows, order, field_order)
        return reordered, order, stats
