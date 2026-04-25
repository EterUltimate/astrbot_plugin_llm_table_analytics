# -*- coding: utf-8 -*-
"""utils — 工具模块

包含表格加载器和结果格式化器。
"""

from .table_loader import load_table, load_csv, load_excel, load_json
from .result_formatter import format_results

__all__ = [
    "load_table",
    "load_csv",
    "load_excel",
    "load_json",
    "format_results",
]
