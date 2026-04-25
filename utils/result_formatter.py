# -*- coding: utf-8 -*-
"""result_formatter.py — 结果格式化输出

将批量处理结果格式化为多种输出格式：纯文本、Markdown 表格、JSON、CSV。
"""

from __future__ import annotations

import csv
import io
import json
from typing import Any


def format_text(results: list[dict[str, Any]], fields: list[str] | None = None) -> str:
    """格式化为纯文本列表。"""
    lines: list[str] = []
    for r in results:
        idx = r.get("index", "?")
        if r.get("error"):
            lines.append(f"[{idx}] ❌ {r['error']}")
        else:
            lines.append(f"[{idx}] {r.get('response', '')}")
    return "\n".join(lines)


def format_markdown_table(
    results: list[dict[str, Any]],
    fields: list[str] | None = None,
) -> str:
    """格式化为 Markdown 表格。"""
    if not results:
        return "_（空结果）_"

    # 确定列
    cols = fields or ["index"]
    if cols == ["index"]:
        cols.append("result")

    # 构建表头
    header = "| " + " | ".join(cols) + " |"
    separator = "| " + " | ".join(["---"] * len(cols)) + " |"

    lines = [header, separator]

    for r in results:
        row_values: list[str] = []
        for col in cols:
            if col == "index":
                row_values.append(str(r.get("index", "")))
            elif col == "result":
                resp = r.get("response", "")
                err = r.get("error", "")
                val = resp if not err else f"❌ {err}"
                # 截断过长内容
                if len(val) > 100:
                    val = val[:97] + "..."
                row_values.append(val.replace("|", "\\|").replace("\n", " "))
            else:
                # 从原始行数据获取
                row_data = r.get("row_data", {})
                val = str(row_data.get(col, ""))
                if len(val) > 50:
                    val = val[:47] + "..."
                row_values.append(val.replace("|", "\\|"))
        lines.append("| " + " | ".join(row_values) + " |")

    return "\n".join(lines)


def format_json(results: list[dict[str, Any]], indent: int = 2) -> str:
    """格式化为 JSON 字符串。"""
    # 清理不可序列化的字段
    clean: list[dict[str, Any]] = []
    for r in results:
        entry: dict[str, Any] = {
            "index": r.get("index"),
        }
        if r.get("error"):
            entry["error"] = r["error"]
        else:
            entry["response"] = r.get("response", "")
        # 尝试解析 response 为 JSON
        resp = r.get("response", "")
        if resp:
            try:
                entry["parsed"] = json.loads(resp)
            except (json.JSONDecodeError, TypeError):
                pass
        clean.append(entry)
    return json.dumps(clean, ensure_ascii=False, indent=indent)


def format_csv_output(results: list[dict[str, Any]]) -> str:
    """格式化为 CSV 字符串。"""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["index", "result", "error"])

    for r in results:
        writer.writerow(
            [
                r.get("index", ""),
                r.get("response", ""),
                r.get("error", ""),
            ]
        )

    return buf.getvalue()


def format_summary_with_stats(
    results: list[dict[str, Any]],
    stats: dict[str, Any] | None = None,
    optimization_info: dict[str, Any] | None = None,
) -> str:
    """格式化包含优化统计的摘要报告。"""
    lines: list[str] = []

    # 优化信息
    if optimization_info:
        lines.append("🚀 **优化统计**")
        lines.append(
            f"  行重排前缀增益: {optimization_info.get('avg_prefix_len', 'N/A')} tokens/行"
        )
        lines.append(f"  字段排序: {optimization_info.get('field_order', 'N/A')}")
        lines.append(
            f"  KV Cache 复用率: {optimization_info.get('reuse_ratio', 'N/A')}"
        )
        lines.append("")

    # 结果统计
    success = sum(1 for r in results if not r.get("error"))
    failed = len(results) - success
    lines.append(f"📊 **处理结果**: {success}/{len(results)} 成功")

    if failed > 0:
        lines.append(f"  ⚠️ {failed} 行处理失败")

    return "\n".join(lines)


def format_results(
    results: list[dict[str, Any]],
    fmt: str = "text",
    fields: list[str] | None = None,
    stats: dict[str, Any] | None = None,
) -> str:
    """统一格式化入口。

    Args:
        results: 处理结果列表
        fmt: 输出格式 (text / markdown / json / csv / summary)
        fields: 字段列表（markdown 表格用）
        stats: 优化统计信息

    Returns:
        格式化后的文本
    """
    formatters = {
        "text": format_text,
        "markdown": format_markdown_table,
        "json": format_json,
        "csv": format_csv_output,
        "summary": lambda r, f=None: format_summary_with_stats(r, stats=stats),
    }

    fn = formatters.get(fmt, format_text)
    return fn(results, fields)
