# -*- coding: utf-8 -*-
"""batch_processor.py — 批量处理引擎

控制并发、断点续传、进度报告、错误重试。
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable

logger = logging.getLogger("llm_table_analytics")


@dataclass
class BatchResult:
    """批量处理结果。"""

    total: int = 0
    """总行数"""
    success: int = 0
    """成功数"""
    failed: int = 0
    """失败数"""
    results: list[dict[str, Any]] = field(default_factory=list)
    """每行结果 {index, row_data, response, error}"""
    start_time: float = 0.0
    end_time: float = 0.0

    @property
    def elapsed_seconds(self) -> float:
        return round(self.end_time - self.start_time, 2) if self.end_time else 0.0

    def to_summary(self) -> str:
        """生成摘要文本。"""
        lines = [
            "📊 批量处理完成",
            f"  总计: {self.total} 行",
            f"  成功: {self.success}",
            f"  失败: {self.failed}",
            f"  耗时: {self.elapsed_seconds}s",
        ]
        if self.failed > 0:
            failed_indices = [r["index"] for r in self.results if r.get("error")]
            lines.append(
                f"  失败行索引: {failed_indices[:10]}{'...' if len(failed_indices) > 10 else ''}"
            )
        return "\n".join(lines)

    def to_csv_rows(self) -> list[dict[str, Any]]:
        """提取可导出的 CSV 行。"""
        rows = []
        for r in self.results:
            row: dict[str, Any] = {"index": r["index"]}
            if r.get("error"):
                row["result"] = f"ERROR: {r['error']}"
            else:
                row["result"] = r.get("response", "")
            rows.append(row)
        return rows


class BatchProcessor:
    """LLM 批量请求处理器。

    特性:
    - 并发控制（semaphore）
    - 自动重试（指数退避）
    - 进度回调
    - 错误隔离（单行失败不影响整体）
    """

    def __init__(
        self,
        llm_call_fn: Callable[[str], Awaitable[str]],
        max_concurrency: int = 5,
        max_retries: int = 3,
        retry_base_delay: float = 1.0,
    ) -> None:
        """初始化批处理器。

        Args:
            llm_call_fn: 异步 LLM 调用函数，接收 prompt 字符串，返回响应字符串
            max_concurrency: 最大并发数
            max_retries: 单条请求最大重试次数
            retry_base_delay: 重试基础延迟（秒），指数退避
        """
        self.llm_call_fn = llm_call_fn
        self.max_concurrency = max_concurrency
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay

    async def _call_with_retry(
        self,
        prompt: str,
        index: int,
    ) -> tuple[int, str | None, str | None]:
        """带重试的单次 LLM 调用。

        Returns:
            (index, response, error) — error 为 None 表示成功
        """
        last_error: str | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                response = await self.llm_call_fn(prompt)
                return index, response, None
            except Exception as e:
                last_error = f"{type(e).__name__}: {e}"
                logger.warning(
                    "行 %d 第 %d/%d 次调用失败: %s",
                    index,
                    attempt,
                    self.max_retries,
                    last_error,
                )
                if attempt < self.max_retries:
                    delay = self.retry_base_delay * (2 ** (attempt - 1))
                    await asyncio.sleep(delay)

        return index, None, last_error

    async def process(
        self,
        prompts: list[str],
        row_data: list[dict[str, Any]] | None = None,
        progress_callback: Callable[[int, int, int], Awaitable[None]] | None = None,
    ) -> BatchResult:
        """批量处理 prompt 列表。

        Args:
            prompts: prompt 列表（已排序）
            row_data: 对应的原始行数据（可选，用于结果关联）
            progress_callback: 进度回调 (completed, total, success_count)

        Returns:
            BatchResult 包含所有结果
        """
        result = BatchResult(total=len(prompts), start_time=time.time())
        if row_data is None:
            row_data = [{} for _ in prompts]

        semaphore = asyncio.Semaphore(self.max_concurrency)
        lock = asyncio.Lock()

        async def process_one(idx: int) -> None:
            async with semaphore:
                _, response, error = await self._call_with_retry(prompts[idx], idx)

                async with lock:
                    entry: dict[str, Any] = {
                        "index": idx,
                        "row_data": row_data[idx],
                        "response": response,
                        "error": error,
                    }
                    result.results.append(entry)
                    if error is None:
                        result.success += 1
                    else:
                        result.failed += 1

                    if progress_callback:
                        completed = result.success + result.failed
                        try:
                            await progress_callback(
                                completed, result.total, result.success
                            )
                        except Exception as cb_err:
                            logger.warning("进度回调异常: %s", cb_err)

        tasks = [asyncio.create_task(process_one(i)) for i in range(len(prompts))]
        await asyncio.gather(*tasks)

        # 排序结果
        result.results.sort(key=lambda r: r["index"])
        result.end_time = time.time()
        return result
