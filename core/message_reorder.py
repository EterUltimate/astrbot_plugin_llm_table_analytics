# -*- coding: utf-8 -*-
"""message_reorder.py — 通用消息重排器

基于 MLSys 2025 论文 "Optimizing LLM Queries in Relational Data Analytics Workloads"
的核心思想：通过重排消息顺序最大化相邻消息间的 token 前缀共享，
从而提高推理引擎 (vLLM / SGLang) 的 KV Cache 复用率。

输入: List[str] — 任意文本消息列表
输出: List[int] — 重排后的索引列表
"""

from __future__ import annotations

import random
from typing import Any

from .similarity import get_similarity_fn, tokenize, token_prefix_length


class MessageReorderer:
    """通用消息重排器。

    支持三种策略:
    - greedy: 贪心策略，每步选择与前一条消息前缀共享最长的消息
    - cluster: 先按相似度聚类，组内贪心排序
    - sequential: 保持原始顺序（对照组）
    """

    def __init__(self, metric: str = "token_prefix", seed: int = 42) -> None:
        """初始化消息重排器。

        Args:
            metric: 相似度度量，可选 token_prefix / jaccard / edit_distance
            seed: 随机种子（用于 cluster 策略的随机初始化）
        """
        self.metric = metric
        self.sim_fn = get_similarity_fn(metric)
        self.seed = seed

    def _build_similarity_matrix(self, messages: list[str]) -> list[list[float]]:
        """构建消息间的相似度矩阵。"""
        n = len(messages)
        matrix: list[list[float]] = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                sim = self.sim_fn(messages[i], messages[j])
                matrix[i][j] = sim
                matrix[j][i] = sim
        return matrix

    def _build_prefix_matrix(self, messages: list[str]) -> list[list[int]]:
        """构建 token 前缀共享矩阵（用于缓存命中率估算）。

        返回矩阵中 prefix_matrix[i][j] 表示 messages[i] 和 messages[j]
        的公共 token 前缀长度。
        """
        n = len(messages)
        tokenized = [tokenize(m) for m in messages]
        matrix: list[list[int]] = [[0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                plen = token_prefix_length(tokenized[i], tokenized[j])
                matrix[i][j] = plen
                matrix[j][i] = plen
        return matrix

    def greedy_reorder(self, messages: list[str]) -> list[int]:
        """贪心重排策略。

        从最长的消息开始，每步选择与前一条消息前缀共享最长的未使用消息。

        Args:
            messages: 待重排的消息列表

        Returns:
            重排后的索引列表
        """
        n = len(messages)
        if n <= 1:
            return list(range(n))

        prefix_matrix = self._build_prefix_matrix(messages)
        used: set[int] = set()

        # 选择第一条消息：选择与其他消息前缀共享总和最大的
        best_first = 0
        best_sum = -1
        for i in range(n):
            s = sum(prefix_matrix[i][j] for j in range(n) if j != i)
            if s > best_sum:
                best_sum = s
                best_first = i

        order: list[int] = [best_first]
        used.add(best_first)

        # 贪心扩展：每步选择与前一条消息前缀共享最长的
        while len(order) < n:
            last = order[-1]
            best_next = -1
            best_prefix = -1
            for j in range(n):
                if j not in used:
                    if prefix_matrix[last][j] > best_prefix:
                        best_prefix = prefix_matrix[last][j]
                        best_next = j
            if best_next == -1:
                # 所有剩余消息前缀共享为 0，按原序补充
                for j in range(n):
                    if j not in used:
                        best_next = j
                        break
            order.append(best_next)
            used.add(best_next)

        return order

    def cluster_reorder(self, messages: list[str]) -> list[int]:
        """基于相似度聚类的重排策略。

        先用贪心聚类将消息分组，然后组内贪心排序，
        组间按组中心相似度排序。

        Args:
            messages: 待重排的消息列表

        Returns:
            重排后的索引列表
        """
        n = len(messages)
        if n <= 1:
            return list(range(n))

        sim_matrix = self._build_similarity_matrix(messages)
        rng = random.Random(self.seed)

        # 贪心聚类：每个簇的半径不超过阈值
        clusters: list[list[int]] = []
        assigned: set[int] = set()

        # 动态确定阈值：取所有相似度中位数 * 0.8
        all_sims: list[float] = []
        for i in range(n):
            for j in range(i + 1, n):
                all_sims.append(sim_matrix[i][j])
        all_sims.sort()
        threshold = all_sims[len(all_sims) // 2] * 0.8 if all_sims else 0.5
        threshold = max(threshold, 0.1)  # 下界保护

        indices = list(range(n))
        rng.shuffle(indices)

        for idx in indices:
            if idx in assigned:
                continue
            # 找到最近的簇
            best_cluster = -1
            best_sim = threshold
            for ci, cluster in enumerate(clusters):
                # 与簇中心的相似度
                center = cluster[len(cluster) // 2]
                if sim_matrix[idx][center] >= best_sim:
                    best_sim = sim_matrix[idx][center]
                    best_cluster = ci
            if best_cluster >= 0:
                clusters[best_cluster].append(idx)
            else:
                clusters.append([idx])
            assigned.add(idx)

        # 簇间排序：按第一个元素（即原始聚类中先出现的）排序
        # 这里简单按簇大小降序，大簇优先（更多内部共享）
        clusters.sort(key=lambda c: -len(c))

        # 组内贪心排序
        order: list[int] = []
        for cluster in clusters:
            if len(cluster) <= 1:
                order.extend(cluster)
            else:
                cluster_msgs = [messages[i] for i in cluster]
                # 使用贪心策略在簇内排序
                sub_reorderer = MessageReorderer(metric=self.metric, seed=self.seed)
                sub_order = sub_reorderer.greedy_reorder(cluster_msgs)
                order.extend(cluster[i] for i in sub_order)

        return order

    def compute_reorder_stats(
        self, messages: list[str], order: list[int]
    ) -> dict[str, Any]:
        """计算重排后的统计信息。

        Args:
            messages: 原始消息列表
            order: 重排后的索引列表

        Returns:
            包含统计信息的字典:
            - avg_prefix_len: 相邻消息平均共享前缀 token 数
            - total_shared_tokens: 总共享 token 数（相邻对之和）
            - estimated_cache_hit_rate: 预估 KV Cache 命中率 (0~1)
            - max_prefix_len: 最大共享前缀长度
            - min_prefix_len: 最小共享前缀长度
        """
        if len(order) <= 1:
            return {
                "avg_prefix_len": 0.0,
                "total_shared_tokens": 0,
                "estimated_cache_hit_rate": 0.0,
                "max_prefix_len": 0,
                "min_prefix_len": 0,
            }

        reordered = [messages[i] for i in order]
        prefix_matrix = self._build_prefix_matrix(reordered)

        # 计算相邻对的前缀共享
        pair_prefixes: list[int] = []
        for k in range(len(order) - 1):
            plen = prefix_matrix[k][k + 1]
            pair_prefixes.append(plen)

        total_shared = sum(pair_prefixes)
        avg_prefix = total_shared / len(pair_prefixes) if pair_prefixes else 0.0

        # 估算缓存命中率：共享 token 数 / 总 token 数
        total_tokens = sum(len(tokenize(m)) for m in reordered)
        cache_hit_rate = total_shared / total_tokens if total_tokens > 0 else 0.0

        return {
            "avg_prefix_len": round(avg_prefix, 2),
            "total_shared_tokens": total_shared,
            "estimated_cache_hit_rate": round(cache_hit_rate, 4),
            "max_prefix_len": max(pair_prefixes) if pair_prefixes else 0,
            "min_prefix_len": min(pair_prefixes) if pair_prefixes else 0,
        }

    def reorder(
        self, messages: list[str], strategy: str = "greedy"
    ) -> tuple[list[str], list[int], dict[str, Any]]:
        """完整重排流程。

        Args:
            messages: 待重排的消息列表
            strategy: 排序策略，可选 greedy / cluster / sequential

        Returns:
            三元组:
            - 重排后的消息列表
            - 重排索引列表
            - 统计信息字典
        """
        if strategy == "sequential":
            order = list(range(len(messages)))
        elif strategy == "cluster":
            order = self.cluster_reorder(messages)
        else:
            order = self.greedy_reorder(messages)

        reordered = [messages[i] for i in order]
        stats = self.compute_reorder_stats(messages, order)
        return reordered, order, stats
