# LLM Table Analytics for AstrBot

基于 MLSys 2025 论文 **"Optimizing LLM Queries in Relational Data Analytics Workloads"** 实现的 AstrBot 插件。

## 论文核心思想

在关系型数据分析场景（如分类、实体提取、翻译等）中，对表格数据逐行调用 LLM 开销巨大。论文提出通过**行排序**和**字段排序**来最大化 **KV Cache 复用**，显著降低推理成本。

### 关键技术

1. **行排序 (Row Reordering)**: 贪心算法将相似行排列在一起，最大化相邻请求间的公共 token 前缀
2. **字段排序 (Field Reorder)**: 将跨行重复率高的字段排在前面，使连续请求共享更多前缀
3. **KV Cache 感知 Prompt 构建**: 共享的 system prompt + 字段模板放在前面，逐行变化的数据放在最后

## 安装

将本插件文件夹复制到 AstrBot 的 `data/plugins/` 目录下，重启 AstrBot 即可。

## 命令

### `/table_analyze` — 分析表格

```
/table_analyze <文件路径> [任务名] [--参数]
```

**示例:**
```
/table_analyze data.csv classification --categories=positive,negative,neutral
/table_analyze reviews.xlsx sentiment_analysis
/table_analyze products.csv entity_extraction --extract_fields=name,price,category
/table_analyze news.csv summarization
```

**支持的任务:**
- `classification` — 文本分类
- `entity_extraction` — 实体/信息提取
- `sentiment_analysis` — 情感分析
- `translation` — 翻译
- `summarization` — 摘要
- `deduplication` — 重复检测
- `data_cleaning` — 数据清洗
- `key_info_extraction` — 关键信息提取

**支持的文件格式:**
- CSV (自动检测编码)
- Excel (.xlsx / .xls)
- JSON / JSON Lines
- TSV

### `/table_tasks` — 列出可用任务

```
/table_tasks
```

### `/table_preview` — 预览表格

```
/table_preview <文件路径> [行数]
```

## 配置

在 AstrBot WebUI 的插件配置中设置:

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `chat_provider_id` | LLM Provider ID | (自动使用默认) |
| `max_concurrency` | 最大并发请求数 | 5 |
| `max_retries` | 单条请求最大重试次数 | 3 |
| `similarity_metric` | 行排序相似度度量 | `jaccard` |
| `batch_size` | 每批处理行数 | 20 |

## 项目结构

```
astrbot_plugin_llm_table_analytics/
├── main.py                  # 插件入口
├── metadata.yaml            # 插件元数据
├── _conf_schema.json        # 配置 Schema
├── README.md
├── optimizer/               # 核心优化算法
│   ├── row_reorder.py       # 行排序（论文核心）
│   ├── field_reorder.py     # 字段排序（论文核心）
│   ├── prompt_builder.py    # KV Cache 感知的 Prompt 构建
│   └── similarity.py        # 相似度度量
├── processor/               # 处理引擎
│   ├── batch_processor.py   # 批量处理（并发控制、重试）
│   └── task_registry.py     # 任务模板注册表
└── utils/                   # 工具
    ├── table_loader.py      # 表格加载（CSV/Excel/JSON）
    └── result_formatter.py  # 结果格式化
```

## 引用

```bibtex
@inproceedings{liu2025optimizing,
  title={Optimizing LLM Queries in Relational Data Analytics Workloads},
  author={Liu, Shu and Biswal, Asim and Kamsetty, Amog and Cheng, Audrey and Schroeder, Luis Gaspar and Patel, Liana and Cao, Shiyi and Mo, Xiangxi and Stoica, Ion and Gonzalez, Joseph E. and Zaharia, Matei},
  booktitle={Proceedings of Machine Learning and Systems (MLSys)},
  year={2025}
}
```
