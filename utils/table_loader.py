# -*- coding: utf-8 -*-
"""table_loader.py — CSV / Excel 表格加载器

支持 CSV（含中文编码自动检测）和 Excel（.xlsx/.xls）。
返回统一的 List[dict] 结构。
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
from pathlib import Path

logger = logging.getLogger("llm_table_analytics")


def _try_read_file(path: str, encodings: list[str] | None = None) -> str:
    """尝试多种编码读取文本文件。"""
    if encodings is None:
        encodings = ["utf-8", "utf-8-sig", "gbk", "gb2312", "gb18030", "latin-1"]

    for enc in encodings:
        try:
            with open(path, "r", encoding=enc) as f:
                return f.read()
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise ValueError(f"无法用常见编码读取文件: {path}")


def load_csv(
    path: str,
    delimiter: str = ",",
    max_rows: int = 0,
) -> tuple[list[dict[str, str]], list[str]]:
    """加载 CSV 文件。

    Args:
        path: CSV 文件路径
        delimiter: 分隔符
        max_rows: 最大行数限制（0 表示不限制）

    Returns:
        (行数据列表, 字段名列表)
    """
    content = _try_read_file(path)
    reader = csv.DictReader(io.StringIO(content), delimiter=delimiter)

    fields: list[str] = reader.fieldnames or []
    rows: list[dict[str, str]] = []

    for i, row in enumerate(reader):
        if 0 < max_rows <= i:
            break
        # 将所有值转为字符串
        rows.append({k: str(v or "") for k, v in row.items()})

    return rows, fields


def load_json(path: str, max_rows: int = 0) -> tuple[list[dict[str, str]], list[str]]:
    """加载 JSON 数组文件。

    Args:
        path: JSON 文件路径
        max_rows: 最大行数限制

    Returns:
        (行数据列表, 字段名列表)
    """
    content = _try_read_file(path)
    data = json.loads(content)

    if isinstance(data, dict):
        # 如果是 {columns: [...], data: [[...]]} 格式
        if "data" in data and "columns" in data:
            columns = data["columns"]
            rows = []
            for row_values in data["data"][:max_rows] if max_rows else data["data"]:
                rows.append(
                    {str(columns[j]): str(row_values[j]) for j in range(len(columns))}
                )
            return rows, [str(c) for c in columns]
        # 否则当作单行
        data = [data]

    if not isinstance(data, list):
        raise ValueError("JSON 文件应包含数组或对象")

    rows: list[dict[str, str]] = []
    fields: list[str] = []

    for item in data[:max_rows] if max_rows else data:
        if isinstance(item, dict):
            row = {str(k): str(v) for k, v in item.items()}
            rows.append(row)
            if not fields:
                fields = list(row.keys())

    return rows, fields


def load_excel(
    path: str,
    sheet_name: str | int = 0,
    max_rows: int = 0,
) -> tuple[list[dict[str, str]], list[str]]:
    """加载 Excel 文件（.xlsx / .xls）。

    需要安装 openpyxl（xlsx）或 xlrd（xls）。

    Args:
        path: Excel 文件路径
        sheet_name: Sheet 名称或索引
        max_rows: 最大行数限制

    Returns:
        (行数据列表, 字段名列表)
    """
    try:
        import openpyxl
    except ImportError:
        raise ImportError("加载 Excel 文件需要 openpyxl。请运行: pip install openpyxl")

    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    if isinstance(sheet_name, int):
        ws = wb.worksheets[sheet_name]
    else:
        ws = wb[sheet_name]

    rows: list[dict[str, str]] = []
    fields: list[str] = []

    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i == 0:
            fields = [str(cell or "") for cell in row]
            continue
        if 0 < max_rows and i > max_rows:
            break
        row_dict: dict[str, str] = {}
        for j, val in enumerate(row):
            if j < len(fields):
                row_dict[fields[j]] = str(val or "")
        rows.append(row_dict)

    wb.close()
    return rows, fields


def load_table(
    path: str,
    delimiter: str = ",",
    max_rows: int = 0,
    sheet_name: str | int = 0,
) -> tuple[list[dict[str, str]], list[str], str]:
    """自动检测格式并加载表格文件。

    Args:
        path: 文件路径
        delimiter: CSV 分隔符（仅 CSV 时使用）
        max_rows: 最大行数限制
        sheet_name: Sheet 名称或索引（仅 Excel 时使用）

    Returns:
        (行数据, 字段名列表, 实际格式)

    Raises:
        FileNotFoundError: 文件不存在
        ValueError: 不支持的文件格式
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"文件不存在: {path}")

    ext = Path(path).suffix.lower()

    if ext == ".csv":
        rows, fields = load_csv(path, delimiter, max_rows)
        return rows, fields, "csv"

    elif ext in (".xlsx", ".xls"):
        rows, fields = load_excel(path, sheet_name, max_rows)
        return rows, fields, "excel"

    elif ext == ".json":
        rows, fields = load_json(path, max_rows)
        return rows, fields, "json"

    elif ext == ".tsv":
        rows, fields = load_csv(path, "\t", max_rows)
        return rows, fields, "tsv"

    else:
        raise ValueError(
            f"不支持的文件格式: {ext}。支持: .csv, .tsv, .json, .xlsx, .xls"
        )
