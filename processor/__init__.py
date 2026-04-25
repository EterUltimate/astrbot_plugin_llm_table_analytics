# -*- coding: utf-8 -*-
"""processor — 批量处理引擎

包含任务模板注册表和批量请求处理器。
"""

from .batch_processor import BatchProcessor, BatchResult
from .task_registry import TaskRegistry, TaskTemplate, BUILTIN_TASKS

__all__ = [
    "BatchProcessor",
    "BatchResult",
    "TaskRegistry",
    "TaskTemplate",
    "BUILTIN_TASKS",
]
