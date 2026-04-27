# 迁移指南: v1 → v2

## 概述

v2.0 是重大版本更新，引入了多项新功能来提升 LLM 输入缓存命中率。本指南帮助用户从 v1 平滑迁移到 v2。

## 配置迁移

### 新增配置项

在 `_conf_schema.json` 或 AstrBot 管理面板中添加以下配置：

```json
{
  "enable_prediction": true,
  "enable_warmup": true,
  "enable_semantic": true,
  "adaptive_concurrency": true,
  "history_file": ""
}
```

| 配置项 | 说明 | 建议 |
|--------|------|------|
| `enable_prediction` | 启用命中率预测 | 生产环境建议开启 |
| `enable_warmup` | 启用缓存预热 | 高频调用场景建议开启 |
| `enable_semantic` | 启用语义相似度 | 消息语义差异大时建议开启 |
| `adaptive_concurrency` | 启用自适应并发 | 建议始终开启 |
| `history_file` | 历史数据路径 | 留空使用默认路径 |

### 向后兼容

v2 完全兼容 v1 的所有配置项：
- `metric` - 仍然有效
- `strategy` - 新增 `auto` 选项（自动推荐）
- `max_concurrency` - 仍然有效
- `max_retries` - 仍然有效
- `max_context_tokens` - 仍然有效
- `system_prompt` - 仍然有效

## 命令变化

### 新增命令

| 命令 | 说明 |
|------|------|
| `/kvcache_compare` | 全策略对比（6 种组合） |
| `/kvcache_stats` | 查看优化器统计信息 |

### 更新的命令

| 命令 | v1 用法 | v2 用法 |
|------|---------|---------|
| `/kvcache_reorder` | `/kvcache_reorder [strategy]` | `/kvcache_reorder [strategy] [algorithm]` |
| `/kvcache_analyze` | 基础分析 | 全策略对比分析 |
| `/kvcache_batch` | 基础批量调用 | 智能批量调用（含预热） |

### algorithm 参数

- `auto` - 自动选择（默认）
- `basic` - 基础算法（贪心/聚类）
- `advanced` - 高级算法（DP/模拟退火/分层）

## 代码迁移

### 如果使用 CacheOptimizer（基础优化器）

v1 代码仍然完全兼容，无需修改：

```python
from pipeline.cache_optimizer import CacheOptimizer

optimizer = CacheOptimizer(
    metric="token_prefix",
    strategy="greedy",
    system_prompt="You are an analyst"
)
result = optimizer.optimize(messages)
```

### 迁移到 SmartOptimizer（推荐）

如需使用 v2 新功能，替换为 SmartOptimizer：

```python
from pipeline.smart_optimizer import SmartOptimizer

# v2 智能优化器
optimizer = SmartOptimizer(
    metric="token_prefix",
    system_prompt="You are an analyst",
    enable_prediction=True,      # 启用预测
    enable_warmup=True,          # 启用预热
    enable_semantic=True,        # 启用语义相似度
)

# 自动选择最优策略和算法
result = optimizer.optimize(messages, task="数据分析")

# 访问新功能
print(f"推荐策略: {result.strategy}")
print(f"推荐算法: {result.algorithm}")
print(f"预估命中率: {result.cache_estimate['overall_hit_rate']:.2%}")

# 缓存预热
if result.warmup_prompts:
    for prompt in result.warmup_prompts:
        await llm_call(prompt)

# 记录反馈改进预测
optimizer.record_feedback(
    strategy=result.strategy,
    estimated_rate=result.cache_estimate['overall_hit_rate'],
    actual_rate=actual_hit_rate,
    messages=messages,
)
```

### 批量引擎迁移

从基础 BatchEngine 迁移到 AdaptiveBatchEngine：

```python
# v1
from pipeline.batch_engine import BatchEngine
engine = BatchEngine(llm_call_fn, max_concurrency=5)

# v2（推荐）
from pipeline.adaptive_batch_engine import AdaptiveBatchEngine
engine = AdaptiveBatchEngine(
    llm_call_fn,
    max_concurrency=5,
    adaptive_concurrency=True,    # 根据缓存共享率动态调整
    cache_aware_scheduling=True,  # 缓存感知调度
)
```

## 性能调优建议

### 场景 1: 大量相似消息（如批量数据分析）

```json
{
  "strategy": "auto",
  "enable_semantic": false,
  "enable_warmup": true,
  "adaptive_concurrency": true
}
```

原因：相似消息不需要语义分析，token 前缀共享已足够。预热可以进一步提升首次请求速度。

### 场景 2: 异构消息（混合类型查询）

```json
{
  "strategy": "auto",
  "enable_semantic": true,
  "enable_warmup": false,
  "adaptive_concurrency": true
}
```

原因：语义相似度可以帮助识别隐藏的缓存友好配对。异构消息预热效果有限。

### 场景 3: 高频固定任务

```json
{
  "strategy": "greedy",
  "enable_prediction": true,
  "enable_warmup": true,
  "history_file": "/path/to/history.json"
}
```

原因：固定任务可以积累历史数据，预测模型会越来越准确。指定 history_file 持久化数据。

## 常见问题

### Q: v2 是否兼容 v1 的插件？
A: 是的，v2 完全向后兼容。所有 v1 API 都保持不变。

### Q: 启用语义相似度会影响性能吗？
A: 会略微增加计算时间（约 10-20%），但通常可以忽略不计（毫秒级）。对于大量消息（>100 条），建议使用 hierarchical 策略。

### Q: 历史数据文件会很大吗？
A: 默认只保留最近 1000 条记录。每条记录约 200 字节，最大约 200KB。

### Q: 自适应并发会降低吞吐量吗？
A: 在高缓存共享场景下，降低并发实际上会提升整体吞吐量（因为缓存复用减少了重复计算）。在低缓存共享场景下，会使用最大并发。

## 回滚

如需回滚到 v1，只需：
1. 恢复 v1 的 `main.py`
2. 删除新增的 core/ 和 pipeline/ 文件
3. 恢复 v1 的 `_conf_schema.json`

v1 的核心文件（未修改）：
- `core/message_reorder.py`
- `core/similarity.py`
- `pipeline/cache_optimizer.py`
- `pipeline/batch_engine.py`
- `utils/result_formatter.py`
