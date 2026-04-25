# -*- coding: utf-8 -*-
"""task_registry.py — 内置任务模板注册表

预定义常见表格分析任务（分类、实体提取、情感分析、翻译、摘要等），
用户可通过名称引用，也可自定义任务。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TaskTemplate:
    """任务模板定义。"""

    name: str
    """任务名称（英文标识）"""
    display_name: str
    """展示名称"""
    description: str
    """任务描述"""
    category: str
    """任务分类"""
    prompt_template: str
    """Prompt 模板，支持 {fields} 和 {extra} 占位符"""
    output_format: str = "text"
    """输出格式: text / json / list"""
    required_params: list[str] = field(default_factory=list)
    """必需参数列表"""


# ---------------------------------------------------------------------------
# 内置任务模板
# ---------------------------------------------------------------------------

BUILTIN_TASKS: dict[str, TaskTemplate] = {
    "classification": TaskTemplate(
        name="classification",
        display_name="文本分类",
        description="对表格中的文本进行分类",
        category="analysis",
        prompt_template=(
            "Classify the following data.\n"
            "Categories: {categories}\n"
            "Respond with ONLY the category name."
        ),
        output_format="text",
        required_params=["categories"],
    ),
    "entity_extraction": TaskTemplate(
        name="entity_extraction",
        display_name="实体提取",
        description="从表格数据中提取指定实体",
        category="extraction",
        prompt_template=(
            "Extract the following information from the data.\n"
            "Fields to extract: {extract_fields}\n"
            "Respond in JSON format."
        ),
        output_format="json",
        required_params=["extract_fields"],
    ),
    "sentiment_analysis": TaskTemplate(
        name="sentiment_analysis",
        display_name="情感分析",
        description="分析文本的情感倾向",
        category="analysis",
        prompt_template=(
            "Analyze the sentiment of the text.\n"
            "Respond with one of: positive, negative, neutral.\n"
            "Optionally provide a brief reason."
        ),
        output_format="text",
        required_params=[],
    ),
    "translation": TaskTemplate(
        name="translation",
        display_name="文本翻译",
        description="将文本翻译为指定语言",
        category="transformation",
        prompt_template=(
            "Translate the text to {target_lang}.\nRespond with ONLY the translation."
        ),
        output_format="text",
        required_params=["target_lang"],
    ),
    "summarization": TaskTemplate(
        name="summarization",
        display_name="文本摘要",
        description="为文本生成简洁摘要",
        category="transformation",
        prompt_template=(
            "Summarize the text in one concise sentence.\nFocus on key information."
        ),
        output_format="text",
        required_params=[],
    ),
    "deduplication": TaskTemplate(
        name="deduplication",
        display_name="重复检测",
        description="检测表格中的重复或近似重复行",
        category="analysis",
        prompt_template=(
            "Analyze the data and determine if it is likely a duplicate "
            "or near-duplicate of other entries.\n"
            "Respond with: duplicate / unique\n"
            "Provide a confidence score (0-1)."
        ),
        output_format="text",
        required_params=[],
    ),
    "data_cleaning": TaskTemplate(
        name="data_cleaning",
        display_name="数据清洗",
        description="检测并修复数据中的问题",
        category="quality",
        prompt_template=(
            "Analyze the data for quality issues:\n"
            "- Missing or empty fields\n"
            "- Format inconsistencies\n"
            "- Possible typos or errors\n"
            "Respond with a brief assessment and suggested fixes."
        ),
        output_format="text",
        required_params=[],
    ),
    "key_info_extraction": TaskTemplate(
        name="key_info_extraction",
        display_name="关键信息提取",
        description="从文本中提取关键信息点",
        category="extraction",
        prompt_template=(
            "Extract the key information points from the text.\n"
            "Return as a numbered list."
        ),
        output_format="list",
        required_params=[],
    ),
}


class TaskRegistry:
    """任务注册表，管理内置和自定义任务模板。"""

    def __init__(self) -> None:
        self._tasks: dict[str, TaskTemplate] = dict(BUILTIN_TASKS)

    def register(self, template: TaskTemplate) -> None:
        """注册自定义任务模板。"""
        self._tasks[template.name] = template

    def get(self, name: str) -> TaskTemplate | None:
        """根据名称获取任务模板。"""
        return self._tasks.get(name)

    def list_tasks(self) -> list[dict[str, str]]:
        """列出所有可用任务。

        Returns:
            [{name, display_name, description, category}]
        """
        return [
            {
                "name": t.name,
                "display_name": t.display_name,
                "description": t.description,
                "category": t.category,
            }
            for t in self._tasks.values()
        ]

    def build_task_prompt(
        self,
        task_name: str,
        fields: list[str],
        extra_params: dict[str, Any] | None = None,
    ) -> str:
        """根据任务模板构建完整的 prompt 任务描述。

        Args:
            task_name: 任务名称
            fields: 表格字段列表
            extra_params: 额外参数（如 categories, target_lang 等）

        Returns:
            完整的任务描述文本
        """
        template = self._tasks.get(task_name)
        if template is None:
            return task_name  # 降级为自定义任务名称

        params: dict[str, Any] = {
            "fields": ", ".join(fields),
            **(extra_params or {}),
        }

        try:
            return template.prompt_template.format(**params)
        except KeyError:
            # 缺少必要参数时降级
            return template.prompt_template
