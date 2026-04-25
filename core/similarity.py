# -*- coding: utf-8 -*-
"""similarity.py — 多种相似度度量

支持 Jaccard 相似度、token prefix 匹配、编辑距离。
"""

from __future__ import annotations

from typing import List, Sequence


def tokenize(text: str) -> List[str]:
    """简单的空白 + 标点分词。"""
    if not text:
        return []
    tokens: List[str] = []
    buf: List[str] = []
    for ch in text:
        if ch.isalnum() or ch in "_-":
            buf.append(ch)
        else:
            if buf:
                tokens.append("".join(buf).lower())
                buf = []
            if ch.strip():
                tokens.append(ch)
    if buf:
        tokens.append("".join(buf).lower())
    return tokens


# ---------------------------------------------------------------------------
# Jaccard
# ---------------------------------------------------------------------------


def jaccard_similarity(text_a: str, text_b: str) -> float:
    """基于 token 集合的 Jaccard 系数。"""
    set_a = set(tokenize(text_a))
    set_b = set(tokenize(text_b))
    if not set_a and not set_b:
        return 1.0
    intersection = set_a & set_b
    union = set_a | set_b
    return len(intersection) / len(union)


# ---------------------------------------------------------------------------
# Token Prefix (论文 Incremental Prefix Sharing 核心)
# ---------------------------------------------------------------------------


def token_prefix_length(tokens_a: Sequence[str], tokens_b: Sequence[str]) -> int:
    """计算两个 token 序列的公共前缀长度。"""
    length = 0
    min_len = min(len(tokens_a), len(tokens_b))
    while length < min_len and tokens_a[length] == tokens_b[length]:
        length += 1
    return length


def token_prefix_similarity(text_a: str, text_b: str) -> float:
    """基于公共 token 前缀长度的相似度，归一化到 [0, 1]。"""
    ta = tokenize(text_a)
    tb = tokenize(text_b)
    if not ta and not tb:
        return 1.0
    prefix_len = token_prefix_length(ta, tb)
    max_len = max(len(ta), len(tb))
    return prefix_len / max_len


# ---------------------------------------------------------------------------
# Edit Distance (Levenshtein, normalized)
# ---------------------------------------------------------------------------


def edit_distance(s1: str, s2: str) -> int:
    """经典 Levenshtein 编辑距离。"""
    m, n = len(s1), len(s2)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[n]


def edit_distance_similarity(text_a: str, text_b: str) -> float:
    """归一化编辑距离相似度，1 表示完全相同。"""
    if not text_a and not text_b:
        return 1.0
    dist = edit_distance(text_a, text_b)
    max_len = max(len(text_a), len(text_b))
    return 1.0 - dist / max_len


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_SIMILARITY_REGISTRY: dict[str, callable] = {
    "jaccard": jaccard_similarity,
    "token_prefix": token_prefix_similarity,
    "edit_distance": edit_distance_similarity,
}


def get_similarity_fn(name: str) -> callable:
    """根据名称获取相似度函数。"""
    fn = _SIMILARITY_REGISTRY.get(name)
    if fn is None:
        raise ValueError(
            f"未知相似度度量: {name}，可选: {list(_SIMILARITY_REGISTRY.keys())}"
        )
    return fn
