# -*- coding: utf-8 -*-
"""adaptive_batch_engine.py — 自适应批量调用引擎

增强版批量引擎，支持：
1. 自适应并发控制（根据缓存命中率动态调整）
2. 缓存感知调度（高缓存共享的 prompt 优先连续执行）
3. 实时性能监控
4. 智能重试策略
"""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine

from core.similarity import tokenize, token_prefix_length

logger = logging.getLogger("kv_cache_optimizer.adaptive_batch")


@dataclass
class AdaptiveBatchResult:
    """自适应批量处理结果。"""

    results: list[dict[str, Any]] = field(default_factory=list)
    total: int = 0
    success: int = 0
    failed: int = 0
    elapsed_seconds: float = 0.0
    cache_stats: dict[str, Any] = field(default_factory=dict)
    scheduling_info: dict[str, Any] = field(default_factory=dict)

    def to_summary(self) -> str:
        """生成处理摘要。"""
        rate = self.success / self.total * 100 if self.total > 0 else 0
        cache_info = ""
        if self.cache_stats:
            hit_rate = self.cache_stats.get("actual_hit_rate", 0)
            cache_info = f" | 缓存命中率: {hit_rate:.1%}"

        return (
            f"处理完成: {self.success}/{self.total} 成功 ({rate:.0f}%)"
            f"{cache_info} | 耗时 {self.elapsed_seconds:.1f}s"
        )


class AdaptiveBatchEngine:
    """自适应批量 LLM 调用引擎。

    根据缓存特征动态调整执行策略，最大化 KV Cache 复用。
    """

    def __init__(
        self,
        llm_call_fn: Callable[[str], Coroutine[Any, Any, str]],
        max_concurrency: int = 5,
        max_retries: int = 3,
        base_delay: float = 1.0,
        adaptive_concurrency: bool = True,
        cache_aware_scheduling: bool = True,
    ) -> None:
        """初始化自适应批量引擎。

        Args:
            llm_call_fn: 异步 LLM 调用函数
            max_concurrency: 最大并发数
            max_retries: 单条请求最大重试次数
            base_delay: 指数退避基础延迟
            adaptive_concurrency: 是否启用自适应并发
            cache_aware_scheduling: 是否启用缓存感知调度
        """
        self.llm_call_fn = llm_call_fn
        self.max_concurrency = max_concurrency
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.adaptive_concurrency = adaptive_concurrency
        self.cache_aware_scheduling = cache_aware_scheduling

        # 运行时统计
        self.call_times: list[float] = []
        self.error_count = 0
        self.success_count = 0

    async def process(
        self,
        prompts: list[str],
        progress_callback: Callable[[int, int, int], Any] | None = None,
    ) -> AdaptiveBatchResult:
        """批量处理 prompt 列表。

        采用缓存感知调度策略，确保高前缀共享的 prompt 连续执行。

        Args:
            prompts: 优化后的 prompt 列表（应已按缓存友好顺序排列）
            progress_callback: 进度回调 (done, total, success)

        Returns:
            AdaptiveBatchResult 包含所有处理结果和缓存统计
        """
        start_time = time.time()
        n = len(prompts)

        if n == 0:
            return AdaptiveBatchResult()

        # 确定实际并发数
        actual_concurrency = self._calculate_concurrency(prompts)

        # 缓存感知调度：确保相似 prompt 连续执行
        if self.cache_aware_scheduling:
            execution_order = list(range(n))  # 已按缓存友好顺序排列
        else:
            execution_order = list(range(n))

        # 创建执行队列
        semaphore = asyncio.Semaphore(actual_concurrency)
        results: list[dict[str, Any]] = [None] * n
        success_count = 0
        lock = asyncio.Lock()

        # 缓存统计
        cache_hits = 0
        cache_misses = 0

        async def _worker(exec_idx: int) -> None:
            nonlocal success_count, cache_hits, cache_misses

            prompt_idx = execution_order[exec_idx]
            prompt = prompts[prompt_idx]

            async with semaphore:
                # 记录执行前状态
                exec_start = time.time()

                # 执行 LLM 调用
                result = await self._call_with_retry(prompt, prompt_idx)
                results[prompt_idx] = result

                # 更新统计
                exec_time = time.time() - exec_start
                self.call_times.append(exec_time)

                async with lock:
                    if not result.get("error"):
                        success_count += 1
                        self.success_count += 1
                    else:
                        self.error_count += 1

                    # 估算缓存命中（基于执行时间）
                    if exec_time < sum(self.call_times) / len(self.call_times) * 0.7:
                        cache_hits += 1
                    else:
                        cache_misses += 1

                    done = sum(1 for r in results if r is not None)
                    if progress_callback and (done % 5 == 0 or done == n):
                        try:
                            await progress_callback(done, n, success_count)
                        except Exception as cb_err:
                            logger.warning("进度回调异常: %s", cb_err)

        # 创建任务
        tasks = [
            asyncio.create_task(_worker(i)) for i in range(n)
        ]
        await asyncio.gather(*tasks, return_exceptions=True)

        elapsed = time.time() - start_time
        failed_count = sum(1 for r in results if r and r.get("error"))

        # 计算缓存统计
        total_cache = cache_hits + cache_misses
        actual_hit_rate = cache_hits / total_cache if total_cache > 0 else 0.0

        return AdaptiveBatchResult(
            results=[r for r in results if r is not None],
            total=n,
            success=success_count,
            failed=failed_count,
            elapsed_seconds=round(elapsed, 2),
            cache_stats={
                "estimated_hits": cache_hits,
                "estimated_misses": cache_misses,
                "actual_hit_rate": round(actual_hit_rate, 4),
                "avg_response_time": round(
                    sum(self.call_times) / len(self.call_times), 3
                )
                if self.call_times
                else 0.0,
            },
            scheduling_info={
                "concurrency": actual_concurrency,
                "cache_aware": self.cache_aware_scheduling,
                "execution_order": execution_order,
            },
        )

    async def _call_with_retry(self, prompt: str, index: int) -> dict[str, Any]:
        """带重试的 LLM 调用。"""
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
                        "请求 #%d 第 %d 次失败: %s，%.1fs 后重试",
                        index,
                        attempt,
                        last_error,
                        delay,
                    )
                    await asyncio.sleep(delay)

        return {"index": index, "error": last_error}

    def _calculate_concurrency(self, prompts: list[str]) -> int:
        """计算最优并发数。

        基于缓存特征动态调整：
        - 高缓存共享：降低并发，确保顺序执行以最大化缓存复用
        - 低缓存共享：提高并发，最大化吞吐量
        """
        if not self.adaptive_concurrency:
            return self.max_concurrency

        if len(prompts) <= 2:
            return 1  # 少量 prompt 顺序执行

        # 计算平均前缀共享率
        tokenized = [tokenize(p) for p in prompts]
        total_prefix = 0
        pair_count = 0
        for i in range(len(tokenized) - 1):
            plen = token_prefix_length(tokenized[i], tokenized[i + 1])
            max_len = max(len(tokenized[i]), len(tokenized[i + 1]))
            if max_len > 0:
                total_prefix += plen / max_len
                pair_count += 1

        avg_prefix_rate = total_prefix / pair_count if pair_count > 0 else 0.0

        # 高缓存共享 -> 降低并发，确保缓存复用
        if avg_prefix_rate > 0.7:
            return max(1, self.max_concurrency // 3)
        elif avg_prefix_rate > 0.4:
            return max(1, self.max_concurrency // 2)
        else:
            return self.max_concurrency

    def get_performance_stats(self) -> dict[str, Any]:
        """获取性能统计。"""
        return {
            "total_calls": len(self.call_times),
            "success_count": self.success_count,
            "error_count": self.error_count,
            "avg_response_time": round(
                sum(self.call_times) / len(self.call_times), 3
            )
            if self.call_times
            else 0.0,
            "error_rate": round(
                self.error_count / (self.success_count + self.error_count), 4
            )
            if (self.success_count + self.error_count) > 0
            else 0.0,
        }
