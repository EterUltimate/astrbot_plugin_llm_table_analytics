# -*- coding: utf-8 -*-
"""semantic_similarity.py — 语义相似度计算（支持缓存友好型相似度）

基于 embedding 的语义相似度 + 传统 token 前缀相似度的混合策略，
在保持缓存命中率的同时提升语义相关性排序质量。
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .similarity import tokenize, token_prefix_length


class SemanticSimilarityCalculator:
    """语义相似度计算器。

    结合多种相似度度量，为缓存优化提供更精准的排序依据：
    1. Token 前缀共享长度（直接影响 KV Cache 复用）
    2. 结构相似度（JSON/表格结构的列对齐）
    3. 语义相似度（基于简单词频向量的余弦相似度）
    """

    def __init__(
        self,
        prefix_weight: float = 0.6,
        structural_weight: float = 0.25,
        semantic_weight: float = 0.15,
    ) -> None:
        """初始化相似度计算器。

        Args:
            prefix_weight: token 前缀共享权重（直接影响缓存命中率）
            structural_weight: 结构相似度权重
            semantic_weight: 语义相似度权重
        """
        self.prefix_weight = prefix_weight
        self.structural_weight = structural_weight
        self.semantic_weight = semantic_weight

    def compute_similarity(self, text_a: str, text_b: str) -> float:
        """计算综合相似度分数。

        Returns:
            0~1 之间的相似度分数，越高表示越适合相邻排序
        """
        # Token 前缀相似度（缓存命中率核心指标）
        prefix_sim = self._prefix_similarity(text_a, text_b)

        # 结构相似度
        structural_sim = self._structural_similarity(text_a, text_b)

        # 语义相似度
        semantic_sim = self._semantic_similarity(text_a, text_b)

        # 加权综合
        return (
            self.prefix_weight * prefix_sim
            + self.structural_weight * structural_sim
            + self.semantic_weight * semantic_sim
        )

    def _prefix_similarity(self, text_a: str, text_b: str) -> float:
        """计算 token 前缀共享相似度。"""
        ta = tokenize(text_a)
        tb = tokenize(text_b)
        if not ta and not tb:
            return 1.0
        prefix_len = token_prefix_length(ta, tb)
        max_len = max(len(ta), len(tb))
        return prefix_len / max_len if max_len > 0 else 0.0

    def _structural_similarity(self, text_a: str, text_b: str) -> float:
        """计算结构相似度（针对表格/JSON数据）。"""
        # 检查是否是 JSON
        a_is_json = text_a.strip().startswith(("{", "["))
        b_is_json = text_b.strip().startswith(("{", "["))

        if a_is_json and b_is_json:
            return self._json_structure_similarity(text_a, text_b)

        # 检查是否是表格（包含 | 或 \t 分隔）
        a_is_table = "|" in text_a or "\t" in text_a
        b_is_table = "|" in text_b or "\t" in text_b

        if a_is_table and b_is_table:
            return self._table_structure_similarity(text_a, text_b)

        # 普通文本：检查段落结构
        return self._text_structure_similarity(text_a, text_b)

    def _json_structure_similarity(self, json_a: str, json_b: str) -> float:
        """比较两个 JSON 的结构相似度。"""
        try:
            obj_a = json.loads(json_a)
            obj_b = json.loads(json_b)

            keys_a = self._extract_keys(obj_a)
            keys_b = self._extract_keys(obj_b)

            if not keys_a and not keys_b:
                return 1.0

            intersection = len(keys_a & keys_b)
            union = len(keys_a | keys_b)
            return intersection / union if union > 0 else 0.0
        except (json.JSONDecodeError, TypeError):
            return 0.0

    def _extract_keys(self, obj: Any, prefix: str = "") -> set[str]:
        """递归提取 JSON 对象的所有键路径。"""
        keys: set[str] = set()
        if isinstance(obj, dict):
            for k, v in obj.items():
                key_path = f"{prefix}.{k}" if prefix else k
                keys.add(key_path)
                keys.update(self._extract_keys(v, key_path))
        elif isinstance(obj, list) and obj:
            keys.update(self._extract_keys(obj[0], prefix))
        return keys

    def _table_structure_similarity(self, text_a: str, text_b: str) -> float:
        """比较两个表格的结构相似度（列对齐）。"""
        # 提取表头
        lines_a = [l.strip() for l in text_a.split("\n") if l.strip()]
        lines_b = [l.strip() for l in text_b.split("\n") if l.strip()]

        if not lines_a or not lines_b:
            return 0.0

        # 使用第一行作为表头
        header_a = set(self._extract_columns(lines_a[0]))
        header_b = set(self._extract_columns(lines_b[0]))

        if not header_a and not header_b:
            return 1.0

        intersection = len(header_a & header_b)
        union = len(header_a | header_b)
        return intersection / union if union > 0 else 0.0

    def _extract_columns(self, line: str) -> list[str]:
        """从表格行提取列名。"""
        if "|" in line:
            return [c.strip() for c in line.split("|") if c.strip()]
        return [c.strip() for c in line.split("\t") if c.strip()]

    def _text_structure_similarity(self, text_a: str, text_b: str) -> float:
        """比较普通文本的结构相似度。"""
        # 检查是否有相同的段落标记（如 [System], [Task] 等）
        markers_a = set(self._extract_markers(text_a))
        markers_b = set(self._extract_markers(text_b))

        if not markers_a and not markers_b:
            return 0.5  # 中性值

        intersection = len(markers_a & markers_b)
        union = len(markers_a | markers_b)
        return intersection / union if union > 0 else 0.0

    def _extract_markers(self, text: str) -> list[str]:
        """提取文本中的标记（如 [System], [Task] 等）。"""
        import re
        return re.findall(r"\[([A-Za-z_]+)\]", text)

    def _semantic_similarity(self, text_a: str, text_b: str) -> float:
        """基于词频向量的简单语义相似度（余弦相似度）。"""
        tokens_a = tokenize(text_a)
        tokens_b = tokenize(text_b)

        if not tokens_a and not tokens_b:
            return 1.0
        if not tokens_a or not tokens_b:
            return 0.0

        # 构建词频向量
        vocab = set(tokens_a) | set(tokens_b)
        vec_a = {t: tokens_a.count(t) for t in vocab}
        vec_b = {t: tokens_b.count(t) for t in vocab}

        # 计算余弦相似度
        dot_product = sum(vec_a[t] * vec_b[t] for t in vocab)
        norm_a = sum(v ** 2 for v in vec_a.values()) ** 0.5
        norm_b = sum(v ** 2 for v in vec_b.values()) ** 0.5

        if norm_a == 0 or norm_b == 0:
            return 0.0

        return dot_product / (norm_a * norm_b)

    def compute_cache_score(self, text_a: str, text_b: str) -> dict[str, float]:
        """计算详细的缓存友好度评分。

        Returns:
            包含各维度评分的字典
        """
        return {
            "prefix_sim": self._prefix_similarity(text_a, text_b),
            "structural_sim": self._structural_similarity(text_a, text_b),
            "semantic_sim": self._semantic_similarity(text_a, text_b),
            "overall": self.compute_similarity(text_a, text_b),
        }


class PromptFingerprint:
    """Prompt 指纹生成器，用于快速缓存查找。"""

    @staticmethod
    def generate(prompt: str, granularity: str = "coarse") -> str:
        """生成 prompt 的指纹。

        Args:
            prompt: 输入 prompt
            granularity: 粒度级别
                - coarse: 仅结构指纹（最快）
                - medium: 结构 + 关键词指纹
                - fine: 完整内容哈希（最慢但最精确）

        Returns:
            指纹字符串
        """
        tokens = tokenize(prompt)

        if granularity == "coarse":
            # 提取结构标记
            import re
            markers = re.findall(r"\[([A-Za-z_]+)\]", prompt)
            return f"struct:{','.join(sorted(set(markers)))}"

        elif granularity == "medium":
            # 前 10 个 token + 结构标记
            prefix = " ".join(tokens[:10])
            return hashlib.md5(prefix.encode()).hexdigest()[:16]

        else:  # fine
            return hashlib.sha256(prompt.encode()).hexdigest()

    @staticmethod
    def shared_prefix_fingerprint(prompts: list[str]) -> str:
        """生成一组 prompt 的共享前缀指纹。"""
        if not prompts:
            return ""

        tokens_list = [tokenize(p) for p in prompts]
        min_len = min(len(t) for t in tokens_list)

        # 找到公共前缀
        prefix_len = 0
        for i in range(min_len):
            if all(t[i] == tokens_list[0][i] for t in tokens_list):
                prefix_len += 1
            else:
                break

        shared_prefix = " ".join(tokens_list[0][:prefix_len])
        return hashlib.md5(shared_prefix.encode()).hexdigest()[:16]
