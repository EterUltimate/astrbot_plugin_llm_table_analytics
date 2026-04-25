# -*- coding: utf-8 -*-
"""field_reorder.py — 字段排序算法（论文核心）

分析每个字段跨行的值重复率，将高频重复值的字段排在 prompt 前面，
使连续请求的公共 token 前缀最大化。
"""

from __future__ import annotations

from collections import Counter
from typing import List, Sequence


class FieldReorderer:
    """表格字段重排器。

    核心思想：字段 A 在 N 行中有 N-1 行的值相同，那么把 A 放在最前面，
    相邻请求就能共享 A 对应的 token 前缀。
    """

    def __init__(self, user_priority: dict[str, int] | None = None) -> None:
        """初始化字段重排器。

        Args:
            user_priority: 用户自定义字段优先级 {字段名: 优先级数值}，数值越小越靠前
        """
        self.user_priority = user_priority or {}

    def _compute_field_metrics(
        self,
        rows: List[dict[str, str]],
        fields: Sequence[str],
    ) -> dict[str, dict]:
        """计算每个字段的重复率指标。

        Returns:
            {字段名: {unique_ratio, most_common_freq, most_common_value, total_unique}}
        """
        metrics: dict[str, dict] = {}
        for field in fields:
            values = [str(row.get(field, "")) for row in rows if field in row]
            if not values:
                metrics[field] = {
                    "unique_ratio": 1.0,
                    "most_common_freq": 0,
                    "most_common_value": "",
                    "total_unique": 0,
                    "repeat_score": 0.0,
                }
                continue

            total = len(values)
            counter = Counter(values)
            most_common_val, most_common_freq = counter.most_common(1)[0]
            unique_count = len(counter)

            # 重复率得分：最常见值频率越高 → 越应该排在前面
            # 同时考虑唯一值比例：唯一值越少 → 跨行重复越多
            repeat_score = (most_common_freq / total) * (1.0 - unique_count / total)

            metrics[field] = {
                "unique_ratio": unique_count / total,
                "most_common_freq": most_common_freq,
                "most_common_value": most_common_val,
                "total_unique": unique_count,
                "repeat_score": round(repeat_score, 4),
            }
        return metrics

    def compute_order(
        self,
        rows: List[dict[str, str]],
        fields: Sequence[str] | None = None,
    ) -> tuple[List[str], dict[str, dict]]:
        """计算最优字段顺序。

        排序策略：
        1. 用户自定义优先级的字段排在最前
        2. 剩余字段按重复率得分降序（重复越多越靠前）
        3. 相同得分时按字段名字母序

        Args:
            rows: 表格数据行
            fields: 要排序的字段列表（默认取第一行的所有 key）

        Returns:
            (排序后的字段列表, 各字段指标)
        """
        if not rows:
            return [], {}

        if fields is None:
            fields = list(rows[0].keys())

        metrics = self._compute_field_metrics(rows, fields)

        # 分离用户优先级字段和自动排序字段
        priority_fields: List[str] = []
        auto_fields: List[str] = []

        for f in fields:
            if f in self.user_priority:
                priority_fields.append(f)
            else:
                auto_fields.append(f)

        # 用户优先级字段按用户指定顺序
        priority_fields.sort(key=lambda f: self.user_priority.get(f, 999))

        # 自动排序：重复率得分降序
        auto_fields.sort(key=lambda f: (-metrics[f]["repeat_score"], f))

        ordered = priority_fields + auto_fields
        return ordered, metrics

    def reorder(
        self,
        rows: List[dict[str, str]],
        fields: Sequence[str] | None = None,
    ) -> tuple[List[dict[str, str]], List[str], dict[str, dict]]:
        """完整字段重排流程。

        Returns:
            (重排字段后的行数据, 字段顺序, 字段指标)
        """
        ordered_fields, metrics = self.compute_order(rows, fields)
        reordered_rows = [{f: row.get(f, "") for f in ordered_fields} for row in rows]
        return reordered_rows, ordered_fields, metrics
