# -*- coding: utf-8 -*-
"""batch_engine.py — 通用批量 LLM 调用引擎

支持并发控制、指数退避重试、进度回调、错误隔离。
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine

logger = logging.getLogger("kv_cache_optimizer.batch")


@dataclass
class BatchResult:
    """批量处理结果。"""

    results: list[dict[str, Any]] = field(default_factory=list)
    total: int = 0
    success: int = 0
    failed: int = 0
    elapsed_seconds: float = 0.0

    def to_summary(self) -> str:
        """生成处理摘要。"""
        rate = self.success / self.total * 100 if self.total > 0 else 0
        return (
            f"处理完成: {self.success}/{self.total} 成功 ({rate:.0f}%) | "
            f"耗时 {self.elapsed_seconds:.1f}s"
        )


class BatchEngine:
    """通用批量 LLM 调用引擎。

    使用 Semaphore 控制并发，指数退避策略处理失败请求，
    进度回调支持实时进度追踪。
    """

    def __init__(
        self,
        llm_call_fn: Callable[[str], Coroutine[Any, Any, str]],
        max_concurrency: int = 5,
        max_retries: int = 3,
        base_delay: float = 1.0,
    ) -> None:
        """初始化批量引擎。

        Args:
            llm_call_fn: 异步 LLM 调用函数，接收 prompt 返回文本
            max_concurrency: 最大并发数
            max_retries: 单条请求最大重试次数
            base_delay: 指数退避基础延迟（秒）
        """
        self.llm_call_fn = llm_call_fn
        self.max_concurrency = max_concurrency
        self.max_retries = max_retries
        self.base_delay = base_delay

    async def _call_with_retry(self, prompt: str, index: int) -> dict[str, Any]:
        """带重试的 LLM 调用。

        Args:
            prompt: 待发送的 prompt
            index: 消息原始索引

        Returns:
            包含 index, response 或 error 的字典
        """
        last_error = ""
        for attempt in range(1, self.max_retries + 1):
            try:
                response = await self.llm_call_fn(prompt)
                return {"index": index, "response": response}
            except Exception as e:
                last_error = str(e)
                if attempt < self.max_retries:
                    delay = self.base_delay * (2 ** (attempt - 1))
                    logger.warning(
                        "请求 #%d 第 %d 次失败: %s，%0.1fs 后重试",
                        index,
                        attempt,
                        last_error,
                        delay,
                    )
                    await asyncio.sleep(delay)

        return {"index": index, "error": last_error}

    async def process(
        self,
        prompts: list[str],
        progress_callback: Callable[[int, int, int], Any] | None = None,
    ) -> BatchResult:
        """批量处理 prompt 列表。

        Args:
            prompts: 优化后的 prompt 列表
            progress_callback: 进度回调 (done, total, success)

        Returns:
            BatchResult 包含所有处理结果
        """
        start_time = time.time()
        semaphore = asyncio.Semaphore(self.max_concurrency)
        results: list[dict[str, Any]] = [None] * len(prompts)  # type: ignore[list-item]
        success_count = 0
        lock = asyncio.Lock()

        async def _worker(idx: int, prompt: str) -> None:
            nonlocal success_count
            async with semaphore:
                result = await self._call_with_retry(prompt, idx)
                results[idx] = result

                async with lock:
                    done = sum(1 for r in results if r is not None)
                    if not result.get("error"):
                        success_count += 1

                    if progress_callback:
                        try:
                            await progress_callback(done, len(prompts), success_count)
                        except Exception as cb_err:
                            logger.warning("进度回调异常: %s", cb_err)

        tasks = [
            asyncio.create_task(_worker(i, prompt)) for i, prompt in enumerate(prompts)
        ]
        await asyncio.gather(*tasks, return_exceptions=True)

        elapsed = time.time() - start_time
        failed_count = sum(1 for r in results if r and r.get("error"))

        return BatchResult(
            results=[r for r in results if r is not None],
            total=len(prompts),
            success=success_count,
            failed=failed_count,
            elapsed_seconds=round(elapsed, 2),
        )
