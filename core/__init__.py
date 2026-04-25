# -*- coding: utf-8 -*-
"""core — 核心模块

提供消息重排、Prompt 构建、相似度计算等核心功能。
"""

from __future__ import annotations

from .message_reorder import MessageReorderer
from .prompt_builder import KVCachePromptBuilder
from .similarity import (
    edit_distance,
    edit_distance_similarity,
    get_similarity_fn,
    jaccard_similarity,
    token_prefix_length,
    token_prefix_similarity,
    tokenize,
)

__all__ = [
    "MessageReorderer",
    "KVCachePromptBuilder",
    "tokenize",
    "token_prefix_length",
    "token_prefix_similarity",
    "jaccard_similarity",
    "edit_distance",
    "edit_distance_similarity",
    "get_similarity_fn",
]
