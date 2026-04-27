# -*- coding: utf-8 -*-
"""prompt_optimizer.py — Prompt 结构优化器

优化 prompt 结构以最大化 KV Cache 复用：
1. 共享前缀标准化
2. 动态模板选择
3. 提示词压缩
"""

from __future__ import annotations

import re
from typing import Any

from .similarity import tokenize


class PromptStructureOptimizer:
    """Prompt 结构优化器。

    通过标准化和模板化提高缓存命中率。
    """

    # 常见 prompt 模板
    TEMPLATES = {
        "analysis": {
            "structure": "[System]\n{system}\n\n[Task]\n分析以下数据\n\n[Data]\n{data}\n\n[Requirements]\n{requirements}",
            "fields": ["system", "data", "requirements"],
        },
        "qa": {
            "structure": "[System]\n{system}\n\n[Context]\n{context}\n\n[Question]\n{question}",
            "fields": ["system", "context", "question"],
        },
        "classification": {
            "structure": "[System]\n{system}\n\n[Text]\n{text}\n\n[Categories]\n{categories}",
            "fields": ["system", "text", "categories"],
        },
    }

    def __init__(self, system_prompt: str = "") -> None:
        """初始化优化器。

        Args:
            system_prompt: 默认系统提示词
        """
        self.system_prompt = system_prompt

    def optimize_prompt(
        self,
        content: str,
        task_type: str = "",
        system_prompt: str = "",
    ) -> str:
        """优化单条 prompt 的结构。

        Args:
            content: 原始内容
            task_type: 任务类型（analysis/qa/classification）
            system_prompt: 系统提示词（覆盖默认值）

        Returns:
            优化后的 prompt
        """
        sp = system_prompt or self.system_prompt

        # 尝试匹配模板
        if task_type and task_type in self.TEMPLATES:
            return self._apply_template(content, task_type, sp)

        # 自动检测任务类型
        detected_type = self._detect_task_type(content)
        if detected_type:
            return self._apply_template(content, detected_type, sp)

        # 默认结构
        if sp:
            return f"[System]\n{sp}\n\n[Input]\n{content}"
        return content

    def optimize_batch_prompts(
        self,
        messages: list[str],
        task_type: str = "",
        system_prompt: str = "",
    ) -> list[str]:
        """批量优化 prompt 结构。

        确保所有 prompt 使用统一的结构模板，最大化共享前缀。
        """
        sp = system_prompt or self.system_prompt

        # 统一检测任务类型
        if not task_type:
            task_type = self._detect_common_task_type(messages)

        optimized = []
        for msg in messages:
            optimized.append(self.optimize_prompt(msg, task_type, sp))

        return optimized

    def compress_prompt(self, prompt: str, max_tokens: int = 4000) -> str:
        """压缩 prompt 以适应 token 限制。

        优先保留共享前缀部分，压缩动态内容。
        """
        tokens = tokenize(prompt)
        if len(tokens) <= max_tokens:
            return prompt

        # 尝试识别并压缩不同部分
        # 1. 保留 System 部分
        system_match = re.search(r"\[System\]\n(.*?)(?=\n\n\[|\Z)", prompt, re.DOTALL)
        system_part = system_match.group(0) if system_match else ""

        # 2. 保留结构标记
        structure_markers = re.findall(r"\n\n\[[A-Za-z_]+\]\n", prompt)

        # 3. 压缩内容部分
        content = prompt
        if system_part:
            content = content.replace(system_part, "")

        # 移除多余空白
        content = re.sub(r"\n{3,}", "\n\n", content)
        content = re.sub(r" {2,}", " ", content)

        # 如果还超长，截断内容
        compressed = system_part + content
        compressed_tokens = tokenize(compressed)

        if len(compressed_tokens) > max_tokens:
            # 保留前缀，截断后缀
            keep_tokens = compressed_tokens[:max_tokens - 50]  # 留余量
            # 找到最后一个完整句子
            text = " ".join(keep_tokens)
            last_sentence = text.rfind("。")
            if last_sentence > len(text) * 0.8:
                text = text[: last_sentence + 1]
            compressed = text + "\n\n[Note] Content truncated due to length limit."

        return compressed

    def extract_shared_prefix(self, prompts: list[str]) -> str:
        """提取一组 prompt 的共享前缀。"""
        if not prompts:
            return ""

        tokenized = [tokenize(p) for p in prompts]
        min_len = min(len(t) for t in tokenized)

        prefix_len = 0
        for i in range(min_len):
            if all(t[i] == tokenized[0][i] for t in tokenized):
                prefix_len += 1
            else:
                break

        return " ".join(tokenized[0][:prefix_len])

    def standardize_markers(self, prompt: str) -> str:
        """标准化 prompt 中的标记格式。

        将各种变体统一为标准格式：[System], [Task], [Input] 等
        """
        # 常见变体映射
        marker_map = {
            r"(?i)#+\s*system\s*prompt\s*\n": "[System]\n",
            r"(?i)#+\s*system\s*\n": "[System]\n",
            r"(?i)#+\s*task\s*\n": "[Task]\n",
            r"(?i)#+\s*input\s*\n": "[Input]\n",
            r"(?i)#+\s*context\s*\n": "[Context]\n",
            r"(?i)#+\s*data\s*\n": "[Data]\n",
            r"(?i)#+\s*question\s*\n": "[Question]\n",
            r"(?i)#+\s*requirements?\s*\n": "[Requirements]\n",
        }

        result = prompt
        for pattern, replacement in marker_map.items():
            result = re.sub(pattern, replacement, result)

        return result

    def _detect_task_type(self, content: str) -> str:
        """检测单条内容的任务类型。"""
        content_lower = content.lower()

        # 分类任务特征
        if any(kw in content_lower for kw in ["分类", "classify", "category", "类别"]):
            return "classification"

        # QA 任务特征
        if any(kw in content_lower for kw in ["问题", "question", "回答", "answer", "?"]):
            return "qa"

        # 分析任务特征（默认）
        if any(kw in content_lower for kw in ["分析", "analyze", "统计", "summary"]):
            return "analysis"

        return ""

    def _detect_common_task_type(self, messages: list[str]) -> str:
        """检测一组消息的共同任务类型。"""
        type_counts: dict[str, int] = {}

        for msg in messages:
            t = self._detect_task_type(msg)
            if t:
                type_counts[t] = type_counts.get(t, 0) + 1

        if not type_counts:
            return ""

        return max(type_counts, key=type_counts.get)

    def _apply_template(
        self, content: str, task_type: str, system_prompt: str
    ) -> str:
        """应用模板。"""
        template = self.TEMPLATES.get(task_type)
        if not template:
            return content

        # 尝试从内容中提取字段
        fields = self._extract_fields(content, template["fields"])
        fields["system"] = system_prompt

        # 填充模板
        result = template["structure"]
        for field, value in fields.items():
            result = result.replace(f"{{{field}}}", value)

        return result

    def _extract_fields(self, content: str, field_names: list[str]) -> dict[str, str]:
        """从内容中提取模板字段。"""
        fields: dict[str, str] = {}

        # 默认将所有内容放入第一个非 system 字段
        main_field = next((f for f in field_names if f != "system"), "data")
        fields[main_field] = content

        # 尝试识别其他字段
        for field in field_names:
            if field == "system":
                continue
            pattern = rf"\[{field.capitalize()}\]\n(.*?)(?=\n\n\[|\Z)"
            match = re.search(pattern, content, re.IGNORECASE | re.DOTALL)
            if match:
                fields[field] = match.group(1).strip()

        return fields


class PrefixCacheWarmer:
    """前缀缓存预热器。

    预加载高频共享前缀到 KV Cache，减少首次请求延迟。
    """

    def __init__(self) -> None:
        """初始化预热器。"""
        self.warmed_prefixes: set[str] = set()

    def generate_warmup_prompts(self, prompts: list[str]) -> list[str]:
        """生成用于缓存预热的 prompt 列表。

        提取共享前缀并生成最小化的预热请求。
        """
        if not prompts:
            return []

        # 提取共享前缀
        optimizer = PromptStructureOptimizer()
        shared_prefix = optimizer.extract_shared_prefix(prompts)

        if not shared_prefix:
            return []

        # 生成预热 prompt
        warmup_prompt = shared_prefix + "\n\n[Warmup] This is a cache warmup request."

        return [warmup_prompt]

    def should_warmup(self, prompts: list[str], threshold: int = 3) -> bool:
        """判断是否需要预热。

        Args:
            prompts: prompt 列表
            threshold: 共享前缀的最小消息数阈值

        Returns:
            是否需要预热
        """
        if len(prompts) < threshold:
            return False

        optimizer = PromptStructureOptimizer()
        shared_prefix = optimizer.extract_shared_prefix(prompts)

        if not shared_prefix:
            return False

        # 检查是否已经预热过
        prefix_hash = hash(shared_prefix) % 1000000
        if prefix_hash in self.warmed_prefixes:
            return False

        return True

    def mark_warmed(self, prompts: list[str]) -> None:
        """标记前缀已预热。"""
        optimizer = PromptStructureOptimizer()
        shared_prefix = optimizer.extract_shared_prefix(prompts)
        if shared_prefix:
            prefix_hash = hash(shared_prefix) % 1000000
            self.warmed_prefixes.add(prefix_hash)
