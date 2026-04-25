# KV Cache Optimizer for AstrBot

基于 MLSys 2025 论文 **"Optimizing LLM Queries in Relational Data Analytics Workloads"** 实现的 AstrBot 插件。

## 核心思路

论文发现：在批量 LLM 数据分析场景下，通过**重排输入消息顺序**最大化相邻消息间的 **token 前缀共享**，可以显著提高推理引擎（vLLM / SGLang）的 **KV Cache 复用率**，从而降低推理成本、提升吞吐。

本插件将这一思想工程化为通用 AstrBot 插件，支持：
- **消息重排优化** — 贪心 / 聚类 / 顺序三种策略
- **缓存命中率分析** — 量化优化效果
- **批量 LLM 调用** — 并发控制 + 指数退避重试 + 自动重排
- **多策略对比** — 直观对比不同策略的收益

## 安装

```bash
# 通过 AstrBot 插件市场（待上架）
# 或手动克隆到插件目录
cd ~/.astrbot/data/plugins
git clone https://github.com/EterUltimate/astrbot_plugin_llm_table_analytics.git
```

## 命令

| 命令 | 说明 |
|------|------|
| `/kvcache_reorder [strategy]` | 消息重排优化 |
| `/kvcache_analyze` | 缓存命中率分析 |
| `/kvcache_batch [task]` | 批量 LLM 调用 |
| `/kvcache_compare` | 多策略对比 |
| `/kvcache_help` | 帮助信息 |

## 配置

在 AstrBot 管理面板或 `_conf_schema.json` 中配置：

```json
{
  "metric": "token_prefix",
  "strategy": "greedy",
  "max_concurrency": 5,
  "max_retries": 3,
  "system_prompt": ""
}
```

## 项目结构

```
astrbot_plugin_llm_table_analytics/
├── main.py                 # 插件入口（AstrBot 命令注册）
├── metadata.yaml           # 插件元数据
├── _conf_schema.json       # 配置 Schema
├── core/                   # 核心算法
│   ├── message_reorder.py  # 消息重排（贪心/聚类）
│   ├── prompt_builder.py   # KV Cache 感知 Prompt 构建
│   └── similarity.py       # 相似度计算（Jaccard/Token Prefix/编辑距离）
├── pipeline/               # 调用管道
│   ├── cache_optimizer.py  # 优化引擎编排
│   └── batch_engine.py     # 批量调用引擎（并发+重试）
└── utils/                  # 工具
    └── result_formatter.py # 结果格式化输出
```

## 论文引用

```bibtex
@inproceedings{liu2025optimizing,
  title={Optimizing LLM Queries in Relational Data Analytics Workloads},
  author={Liu, Shu and Biswal, Asim and Kamsetty, Amog and Cheng, Audrey and Schroeder, Luis Gaspar and Patel, Liana and Cao, Shiyi and Mo, Xiangxi and Stoica, Ion and Gonzalez, Joseph E. and Zaharia, Matei},
  booktitle={MLSys},
  year={2025}
}
```

## License

MIT
