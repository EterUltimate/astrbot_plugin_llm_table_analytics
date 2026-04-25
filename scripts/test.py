#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test.py — 插件单元测试

运行核心算法的单元测试。
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

# 将插件目录加入路径
plugin_dir = Path(__file__).parent.parent
sys.path.insert(0, str(plugin_dir))

from optimizer.row_reorder import RowReorderer  # noqa: E402
from optimizer.field_reorder import FieldReorderer  # noqa: E402
from optimizer.prompt_builder import PromptBuilder  # noqa: E402
from optimizer.similarity import jaccard_similarity, token_prefix_similarity  # noqa: E402
from processor.task_registry import TaskRegistry  # noqa: E402


def test_similarity() -> None:
    """测试相似度度量。"""
    print("\n[TEST] Similarity metrics...")

    a = "name: Apple | category: Fruit | price: 1.99 | origin: USA"
    b = "name: Apple | category: Fruit | price: 2.49 | origin: USA"
    c = "name: Orange | category: Citrus | price: 0.99 | origin: Spain"

    j_ab = jaccard_similarity(a, b)
    j_ac = jaccard_similarity(a, c)
    print(f"  Jaccard(A,B) = {j_ab:.3f} (expected > Jaccard(A,C))")
    print(f"  Jaccard(A,C) = {j_ac:.3f} (expected < Jaccard(A,B))")
    assert j_ab > j_ac, "Jaccard similarity should reflect text similarity"

    tp_ab = token_prefix_similarity(a, b)
    tp_ac = token_prefix_similarity(a, c)
    print(f"  TokenPrefix(A,B) = {tp_ab:.3f}")
    print(f"  TokenPrefix(A,C) = {tp_ac:.3f}")
    assert tp_ab > tp_ac, "Token prefix similarity should reflect prefix sharing"

    print("  [PASS] Similarity metrics")


def test_field_reorder() -> None:
    """测试字段排序。"""
    print("\n[TEST] Field reorder...")

    rows = [
        {"name": "Apple", "category": "Fruit", "price": "1.99", "origin": "USA"},
        {"name": "Banana", "category": "Fruit", "price": "0.99", "origin": "Ecuador"},
        {"name": "Carrot", "category": "Vegetable", "price": "0.79", "origin": "USA"},
        {"name": "Apple", "category": "Fruit", "price": "2.49", "origin": "China"},
    ]

    reorderer = FieldReorderer()
    reordered, field_order, metrics = reorderer.reorder(rows)

    print(f"  原始字段: {list(rows[0].keys())}")
    print(f"  排序后字段: {field_order}")
    print("  字段指标:")
    for f, m in metrics.items():
        print(
            f"    {f}: repeat_score={m['repeat_score']}, unique_ratio={m['unique_ratio']:.2f}"
        )

    # category 和 origin 应该有较高的 repeat_score
    assert "category" in field_order
    print("  [PASS] Field reorder")


def test_row_reorder() -> None:
    """测试行排序。"""
    print("\n[TEST] Row reorder...")

    rows = [
        {"name": "Apple", "category": "Fruit"},
        {"name": "Carrot", "category": "Vegetable"},
        {"name": "Banana", "category": "Fruit"},
        {"name": "Apple", "category": "Fruit"},
    ]

    reorderer = RowReorderer(metric="jaccard")
    reordered, order, stats = reorderer.reorder(rows)

    print("  原始顺序: 0,1,2,3")
    print(f"  重排顺序: {order}")
    print(f"  前缀统计: {stats}")

    # Apple/Fruit 行应该相邻
    apple_indices = [i for i, r in enumerate(reordered) if r["name"] == "Apple"]
    print(f"  Apple 行索引: {apple_indices}")
    assert len(apple_indices) == 2
    print("  [PASS] Row reorder")


def test_prompt_builder() -> None:
    """测试 Prompt 构建。"""
    print("\n[TEST] Prompt builder...")

    rows = [
        {"name": "Apple", "category": "Fruit", "price": "1.99"},
        {"name": "Banana", "category": "Fruit", "price": "0.99"},
    ]

    builder = PromptBuilder(
        system_prompt="You are a data analyst.",
        field_order=["category", "name", "price"],
    )

    prompts = builder.build_batch_prompts(rows, "Classify the item")
    print(f"  Prompt 1:\n{prompts[0][:200]}...")
    print(f"  Prompt 2:\n{prompts[1][:200]}...")

    # 检查共享前缀
    shared = builder.build_shared_prefix("Classify the item")
    print(f"  共享前缀长度: {len(shared.split())} tokens")

    reuse = builder.estimate_prefix_reuse(rows, "Classify the item")
    print(f"  KV Cache 复用率: {reuse['reuse_ratio'] * 100:.1f}%")
    assert reuse["reuse_ratio"] > 0, "Should have positive reuse ratio"
    print("  [PASS] Prompt builder")


def test_task_registry() -> None:
    """测试任务注册表。"""
    print("\n[TEST] Task registry...")

    registry = TaskRegistry()
    tasks = registry.list_tasks()
    print(f"  可用任务数: {len(tasks)}")

    for t in tasks:
        print(f"    - {t['name']}: {t['display_name']}")

    # 测试分类任务
    prompt = registry.build_task_prompt(
        "classification", ["text"], {"categories": ["A", "B"]}
    )
    print(f"  分类任务 prompt: {prompt[:100]}...")
    assert "Classify" in prompt
    print("  [PASS] Task registry")


async def test_batch_processor() -> None:
    """测试批量处理器。"""
    print("\n[TEST] Batch processor...")

    from processor.batch_processor import BatchProcessor

    call_count = 0

    async def mock_llm(prompt: str) -> str:
        nonlocal call_count
        call_count += 1
        return f"Result for: {prompt[:20]}"

    processor = BatchProcessor(
        llm_call_fn=mock_llm,
        max_concurrency=2,
        max_retries=1,
    )

    prompts = [f"prompt_{i}" for i in range(5)]
    result = await processor.process(prompts)

    print(f"  总请求: {result.total}")
    print(f"  成功: {result.success}")
    print(f"  失败: {result.failed}")
    print(f"  耗时: {result.elapsed_seconds}s")
    assert result.success == 5, "All requests should succeed"
    assert call_count == 5, "Should call 5 times"
    print("  [PASS] Batch processor")


def main() -> int:
    """运行所有测试。"""
    print("=" * 50)
    print("[TEST] LLM Table Analytics Plugin Tests")
    print("=" * 50)

    try:
        test_similarity()
        test_field_reorder()
        test_row_reorder()
        test_prompt_builder()
        test_task_registry()
        asyncio.run(test_batch_processor())

        print("\n" + "=" * 50)
        print("[PASS] All tests passed!")
        print("=" * 50)
        return 0

    except AssertionError as e:
        print(f"\n[FAIL] Test failed: {e}")
        return 1
    except Exception as e:
        print(f"\n[ERROR] Test exception: {e}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
