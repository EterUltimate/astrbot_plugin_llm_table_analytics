# -*- coding: utf-8 -*-
"""advanced_reorder.py — 高级消息重排算法

实现更复杂的重排策略，包括：
1. 动态规划求解最优排序（小数据量）
2. 模拟退火优化（大数据量）
3. 分层重排（先粗粒度聚类，再细粒度排序）
"""

from __future__ import annotations

import logging
import random
from typing import Any

from .semantic_similarity import SemanticSimilarityCalculator
from .similarity import tokenize, token_prefix_length

logger = logging.getLogger("kv_cache_optimizer.reorder")


class AdvancedReorderer:
    """高级消息重排器。

    提供比基础贪心/聚类更优的重排算法：
    - dp: 动态规划（精确解，适合 n <= 15）
    - simulated_annealing: 模拟退火（近似解，适合任意规模）
    - hierarchical: 分层重排（聚类 + 组内 DP）
    """

    def __init__(
        self,
        metric: str = "token_prefix",
        seed: int = 42,
        use_semantic: bool = True,
    ) -> None:
        """初始化高级重排器。

        Args:
            metric: 基础相似度度量
            seed: 随机种子
            use_semantic: 是否使用语义相似度
        """
        self.metric = metric
        self.seed = seed
        self.rng = random.Random(seed)
        self.use_semantic = use_semantic

        if use_semantic:
            self.semantic_calc = SemanticSimilarityCalculator()
        else:
            self.semantic_calc = None

    def reorder(
        self,
        messages: list[str],
        strategy: str = "hierarchical",
        system_prompt: str = "",
    ) -> tuple[list[str], list[int], dict[str, Any]]:
        """执行高级重排。

        Args:
            messages: 消息列表
            strategy: 重排策略 (dp / simulated_annealing / hierarchical)
            system_prompt: 系统提示词（用于计算实际 prompt 的前缀共享）

        Returns:
            重排后的消息列表、索引列表、统计信息
        """
        n = len(messages)
        if n <= 1:
            return messages, list(range(n)), self._empty_stats()

        # 构建完整 prompt（包含系统提示词）用于计算
        full_messages = []
        for msg in messages:
            if system_prompt:
                full_msg = f"[System]\n{system_prompt}\n\n[Input]\n{msg}"
            else:
                full_msg = msg
            full_messages.append(full_msg)

        if strategy == "dp" and n <= 15:
            order = self._dp_reorder(full_messages)
        elif strategy == "simulated_annealing":
            order = self._sa_reorder(full_messages)
        else:  # hierarchical
            order = self._hierarchical_reorder(full_messages)

        reordered = [messages[i] for i in order]
        stats = self._compute_stats(full_messages, order)

        return reordered, order, stats

    def _dp_reorder(self, messages: list[str]) -> list[int]:
        """动态规划求解最优排序（精确解）。

        状态: dp[mask][last] = 以 last 结尾的 mask 子集的最大前缀共享
        复杂度: O(n^2 * 2^n)，适合 n <= 15
        """
        n = len(messages)
        if n == 0:
            return []
        if n == 1:
            return [0]

        # 预计算前缀共享矩阵
        prefix_matrix = self._build_prefix_matrix(messages)

        # DP 表
        INF = float("-inf")
        dp: list[list[float]] = [[INF] * n for _ in range(1 << n)]
        parent: list[list[int]] = [[-1] * n for _ in range(1 << n)]

        # 初始化：每个单独的元素
        for i in range(n):
            dp[1 << i][i] = 0

        # 状态转移
        for mask in range(1 << n):
            for last in range(n):
                if not (mask & (1 << last)):
                    continue
                if dp[mask][last] == INF:
                    continue

                for nxt in range(n):
                    if mask & (1 << nxt):
                        continue
                    new_mask = mask | (1 << nxt)
                    new_val = dp[mask][last] + prefix_matrix[last][nxt]
                    if new_val > dp[new_mask][nxt]:
                        dp[new_mask][nxt] = new_val
                        parent[new_mask][nxt] = last

        # 找到最优解
        full_mask = (1 << n) - 1
        best_last = max(range(n), key=lambda i: dp[full_mask][i])

        # 回溯路径
        order: list[int] = []
        mask = full_mask
        last = best_last
        while last != -1:
            order.append(last)
            prev = parent[mask][last]
            mask ^= (1 << last)
            last = prev

        order.reverse()
        return order

    def _sa_reorder(self, messages: list[str]) -> list[int]:
        """模拟退火求解近似最优排序。

        适合大规模数据，通过随机扰动和概率接受准则逃离局部最优。
        """
        n = len(messages)
        if n <= 2:
            return list(range(n))

        prefix_matrix = self._build_prefix_matrix(messages)

        # 初始解：贪心解
        current_order = self._greedy_init(prefix_matrix)
        current_score = self._evaluate_order(current_order, prefix_matrix)

        best_order = current_order[:]
        best_score = current_score

        # 退火参数
        temperature = 10.0
        cooling_rate = 0.995
        min_temperature = 0.01
        iterations_per_temp = n * 10

        while temperature > min_temperature:
            for _ in range(iterations_per_temp):
                # 生成邻域解：交换两个位置
                new_order = current_order[:]
                i, j = self.rng.sample(range(n), 2)
                new_order[i], new_order[j] = new_order[j], new_order[i]

                new_score = self._evaluate_order(new_order, prefix_matrix)
                delta = new_score - current_score

                # 接受准则
                if delta > 0 or self.rng.random() < pow(2.71828, delta / temperature):
                    current_order = new_order
                    current_score = new_score

                    if current_score > best_score:
                        best_order = current_order[:]
                        best_score = current_score

            temperature *= cooling_rate

        return best_order

    def _hierarchical_reorder(self, messages: list[str]) -> list[int]:
        """分层重排策略。

        1. 先按语义相似度聚类（粗粒度）
        2. 对每个簇内部使用 DP 精确排序（细粒度）
        3. 簇间按连接强度排序
        """
        n = len(messages)
        if n <= 10:
            # 小数据量直接用 DP
            return self._dp_reorder(messages)

        prefix_matrix = self._build_prefix_matrix(messages)

        # 第一步：贪心聚类
        clusters = self._greedy_cluster(messages, prefix_matrix)

        # 第二步：簇内 DP 排序
        cluster_orders: list[list[int]] = []
        for cluster in clusters:
            if len(cluster) <= 15:
                cluster_msgs = [messages[i] for i in cluster]
                sub_order = self._dp_reorder(cluster_msgs)
                cluster_orders.append([cluster[i] for i in sub_order])
            else:
                # 大簇用模拟退火
                cluster_msgs = [messages[i] for i in cluster]
                sub_order = self._sa_reorder(cluster_msgs)
                cluster_orders.append([cluster[i] for i in sub_order])

        # 第三步：簇间排序（按簇间连接强度）
        if len(cluster_orders) == 1:
            return cluster_orders[0]

        # 计算簇间连接强度
        cluster_strengths: list[list[float]] = []
        for i, c1 in enumerate(cluster_orders):
            strengths: list[float] = []
            for j, c2 in enumerate(cluster_orders):
                if i == j:
                    strengths.append(0.0)
                    continue
                # 计算两个簇之间的平均前缀共享
                total = 0.0
                count = 0
                for idx1 in c1:
                    for idx2 in c2:
                        total += prefix_matrix[idx1][idx2]
                        count += 1
                strengths.append(total / count if count > 0 else 0.0)
            cluster_strengths.append(strengths)

        # 贪心连接簇
        used_clusters: set[int] = set()
        final_order: list[int] = []

        # 从最大的簇开始
        first_cluster = max(range(len(cluster_orders)), key=lambda i: len(cluster_orders[i]))
        final_order.extend(cluster_orders[first_cluster])
        used_clusters.add(first_cluster)

        while len(used_clusters) < len(cluster_orders):
            last_idx = final_order[-1]
            best_cluster = -1
            best_strength = -1.0

            for ci in range(len(cluster_orders)):
                if ci in used_clusters:
                    continue
                # 计算当前最后一个元素与目标簇的连接强度
                strength = sum(prefix_matrix[last_idx][idx] for idx in cluster_orders[ci])
                strength /= len(cluster_orders[ci])
                if strength > best_strength:
                    best_strength = strength
                    best_cluster = ci

            if best_cluster >= 0:
                final_order.extend(cluster_orders[best_cluster])
                used_clusters.add(best_cluster)
            else:
                break

        return final_order

    def _build_prefix_matrix(self, messages: list[str]) -> list[list[float]]:
        """构建前缀共享矩阵。"""
        n = len(messages)
        matrix: list[list[float]] = [[0.0] * n for _ in range(n)]

        tokenized = [tokenize(m) for m in messages]

        for i in range(n):
            for j in range(i + 1, n):
                if self.semantic_calc:
                    # 使用综合相似度
                    sim = self.semantic_calc.compute_similarity(messages[i], messages[j])
                    # 转换为 "等效前缀长度"
                    max_len = max(len(tokenized[i]), len(tokenized[j]))
                    plen = sim * max_len
                else:
                    plen = token_prefix_length(tokenized[i], tokenized[j])

                matrix[i][j] = plen
                matrix[j][i] = plen

        return matrix

    def _greedy_init(self, prefix_matrix: list[list[float]]) -> list[int]:
        """贪心算法生成初始解。"""
        n = len(prefix_matrix)
        if n == 0:
            return []

        used: set[int] = set()

        # 选择第一条：与其他连接最强的
        best_first = max(
            range(n),
            key=lambda i: sum(prefix_matrix[i][j] for j in range(n) if j != i),
        )

        order = [best_first]
        used.add(best_first)

        while len(order) < n:
            last = order[-1]
            best_next = max(
                (j for j in range(n) if j not in used),
                key=lambda j: prefix_matrix[last][j],
                default=-1,
            )
            if best_next == -1:
                break
            order.append(best_next)
            used.add(best_next)

        return order

    def _greedy_cluster(
        self, messages: list[str], prefix_matrix: list[list[float]]
    ) -> list[list[int]]:
        """贪心聚类。"""
        n = len(messages)
        if n <= 1:
            return [list(range(n))] if n > 0 else []

        # 动态阈值
        all_values = []
        for i in range(n):
            for j in range(i + 1, n):
                all_values.append(prefix_matrix[i][j])
        all_values.sort()
        threshold = all_values[len(all_values) // 2] * 0.5 if all_values else 1.0
        threshold = max(threshold, 1.0)

        clusters: list[list[int]] = []
        assigned: set[int] = set()

        # 按与其他节点的总连接强度排序
        connectivity = [
            (i, sum(prefix_matrix[i][j] for j in range(n) if j != i))
            for i in range(n)
        ]
        connectivity.sort(key=lambda x: -x[1])

        for idx, _ in connectivity:
            if idx in assigned:
                continue

            # 找到最相似的已有簇
            best_cluster = -1
            best_sim = threshold

            for ci, cluster in enumerate(clusters):
                # 计算与簇的平均连接强度
                total = sum(prefix_matrix[idx][j] for j in cluster)
                avg = total / len(cluster)
                if avg >= best_sim:
                    best_sim = avg
                    best_cluster = ci

            if best_cluster >= 0:
                clusters[best_cluster].append(idx)
            else:
                clusters.append([idx])

            assigned.add(idx)

        return clusters

    def _evaluate_order(
        self, order: list[int], prefix_matrix: list[list[float]]
    ) -> float:
        """评估排序质量（总前缀共享）。"""
        total = 0.0
        for i in range(len(order) - 1):
            total += prefix_matrix[order[i]][order[i + 1]]
        return total

    def _compute_stats(
        self, messages: list[str], order: list[int]
    ) -> dict[str, Any]:
        """计算重排统计信息。"""
        n = len(order)
        if n <= 1:
            return self._empty_stats()

        tokenized = [tokenize(messages[i]) for i in order]
        total_tokens = sum(len(t) for t in tokenized)

        pair_prefixes: list[int] = []
        for i in range(n - 1):
            plen = token_prefix_length(tokenized[i], tokenized[i + 1])
            pair_prefixes.append(plen)

        total_shared = sum(pair_prefixes)
        avg_prefix = total_shared / len(pair_prefixes) if pair_prefixes else 0.0

        return {
            "avg_prefix_len": round(avg_prefix, 2),
            "total_shared_tokens": total_shared,
            "estimated_cache_hit_rate": round(total_shared / total_tokens, 4)
            if total_tokens > 0
            else 0.0,
            "max_prefix_len": max(pair_prefixes) if pair_prefixes else 0,
            "min_prefix_len": min(pair_prefixes) if pair_prefixes else 0,
            "strategy": "advanced",
            "algorithm": "dp/sa/hierarchical",
        }

    def _empty_stats(self) -> dict[str, Any]:
        return {
            "avg_prefix_len": 0.0,
            "total_shared_tokens": 0,
            "estimated_cache_hit_rate": 0.0,
            "max_prefix_len": 0,
            "min_prefix_len": 0,
            "strategy": "advanced",
            "algorithm": "none",
        }
