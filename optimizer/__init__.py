# -*- coding: utf-8 -*-
"""optimizer — LLM 查询优化模块

包含论文核心算法：行排序、字段排序、相似度度量、Prompt 构建。
"""

from .row_reorder import RowReorderer
from .field_reorder import FieldReorderer
from .prompt_builder import PromptBuilder
from .similarity import (
    get_similarity_fn,
    jaccard_similarity,
    token_prefix_similarity,
    edit_distance_similarity,
    tokenize,
    token_prefix_length,
)

__all__ = [
    "RowReorderer",
    "FieldReorderer",
    "PromptBuilder",
    "get_similarity_fn",
    "jaccard_similarity",
    "token_prefix_similarity",
    "edit_distance_similarity",
    "tokenize",
    "token_prefix_length",
]
