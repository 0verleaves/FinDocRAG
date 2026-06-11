# Financial RAG Practice

一个面向金融长文档的 RAG 练手项目。当前知识库主要来自 [FinLongEval](https://github.com/valuesimplex/FinLongEval) 风格的金融 PDF 文档，目标是把“文档解析、chunk、索引、检索增强、问答生成、评估体系”串成一条可运行、可验证、适合写进简历的 RAG 工程链路。

> 说明：本项目用于技术学习与实验，不构成任何投资建议。

## 功能概览

- 使用 Docling 解析 PDF，并基于文档结构生成 chunk
- 使用 Qdrant local mode 保存向量索引
- 默认调用硅基流动 API 的 `BAAI/bge-m3` 生成 embedding
- 使用 BM25 + dense vector search + RRF 做混合召回
- 支持硅基流动 `BAAI/bge-reranker-v2-m3` rerank
- 使用 Moonshot Kimi `kimi-k2.5` 做金融 RAG 回答生成
- 提供金融 RAG prompt，要求基于 context 回答、保留数据口径、引用来源
- 支持 Docling 解析缓存、chunk cache、Qdrant manifest 复用与增量更新
- 提供 ingestion report、QA smoke test 和自定义评估体系

## 架构

```text
data/*.pdf
   |
   v
Docling DocumentConverter
   |
   v
Docling HybridChunker
   |
   +----------------------+
   |                      |
   v                      v
SiliconFlow BGE-M3     BM25Retriever
Embedding API             |
   |                      |
   v                      |
Qdrant local vector DB    |
   |                      |
   +----------+-----------+
              v
        Dense + BM25 + RRF
              |
              v
       optional Rerank
              |
              v
       Financial RAG Prompt
              |
              v
        Kimi K2.5 Answer
```

## 目录结构

```text
.
├── code/
│   ├── main.py                         # 主入口：建索引、提问
│   ├── config.py                       # RAG 配置
│   ├── ingestion_report.py             # 文档解析与 chunk 报告
│   ├── qa_smoke_test.py                # 问答 smoke test
│   ├── retrieval_debug.py              # 检索调试入口
│   ├── rag_modules/
│   │   ├── data_preparation.py         # 文档加载、chunk、统计
│   │   ├── embeddings.py               # 本地/硅基流动 embedding
│   │   ├── index_construction.py       # Qdrant 索引、manifest、增量更新
│   │   ├── retrieval_optimization.py   # dense + BM25 + RRF + rerank
│   │   ├── generation_integration.py   # Kimi 生成与金融 RAG prompt
│   │   └── ingestion/                  # Docling loader、cache、文档分类
│   └── eval/
│       ├── run_eval.py                 # 评估入口
│       ├── metrics.py                  # 检索/生成/引用/数值/拒答指标
│       ├── judge.py                    # 可选 LLM Judge
│       ├── reporting.py                # JSON/Markdown 报告
│       └── cases/                      # 评估集
├── data/                               # 本地知识库 PDF，默认不上传
├── docs/                               # 本地资料，默认不上传
└── requirements.txt
```

## 环境准备

推荐使用 Python 3.12。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 配置 API Key

项目默认需要两个服务：

- Moonshot Kimi：用于最终回答生成
- 硅基流动：用于 BGE-M3 embedding 和 bge-reranker-v2-m3 rerank

可以使用环境变量：

```powershell
$env:MOONSHOT_API_KEY="你的 Moonshot Key"
$env:SILICONFLOW_API_KEY="你的硅基流动 Key"
```

也可以使用本地 txt 文件，文件已被 `.gitignore` 忽略：

```text
code/api_key.txt
code/siliconflow_api_key.txt
```

文件内容支持纯 key，也支持：

```text
MOONSHOT_API_KEY=sk-...
SILICONFLOW_API_KEY=sk-...
```

## 准备知识库

把 PDF 文档放到 `data/` 目录下。当前代码会递归扫描 PDF。

```text
data/
├── xxx.pdf
├── yyy.PDF
└── 子目录/
    └── zzz.pdf
```

`data/` 默认被 `.gitignore` 忽略，适合放本地数据集或带版权限制的文档。

## 构建索引

小样本验证：

```powershell
python code\main.py --build-index --limit 1 --parser-mode docling_no_ocr
```

全量构建：

```powershell
python code\main.py --build-index --parser-mode docling_no_ocr
```

常用参数：

- `--limit N`：只处理前 N 个 PDF
- `--offset N`：跳过前 N 个 PDF
- `--file 文件名`：只处理匹配的单个 PDF
- `--parser-mode docling_no_ocr`：Docling 无 OCR 模式，默认推荐
- `--parser-mode docling_ocr`：开启 OCR，适合扫描件，但更慢

索引和缓存会写入本地目录：

```text
code/qdrant_storage/
code/index_manifests/
code/docling_cache/
```

这些目录默认不上传 GitHub。

## 提问

```powershell
python code\main.py --ask "中电港近三年的主营业务毛利率情况如何？变化原因是什么？" --top-k 10 --no-stream
```

查看检索上下文：

```powershell
python code\main.py --ask "中电港近三年的主营业务毛利率情况如何？变化原因是什么？" --top-k 10 --show-context --no-stream
```

关闭 rerank：

```powershell
python code\main.py --ask "问题内容" --retrieval-mode enhanced --no-rerank --no-stream
```

## 文档解析报告

只解析和 chunk，不构建索引：

```powershell
python code\ingestion_report.py --limit 3 --no-index --parser-mode docling_no_ocr
```

报告输出到：

```text
code/ingestion_reports/
```

## Smoke Test

```powershell
python code\qa_smoke_test.py --max-questions 3 --top-k 5 --no-stream
```

## 评估体系

快速检索评估：

```powershell
python code\eval\run_eval.py --cases code\eval\cases\smoke_eval.jsonl --retrieval-only --top-k 5 --retrieval-mode enhanced
```

端到端问答评估：

```powershell
python code\eval\run_eval.py --cases code\eval\cases\finance_eval_v1.jsonl --top-k 5 --retrieval-mode enhanced --no-stream
```

对比 basic / enhanced / no-rerank：

```powershell
python code\eval\run_eval.py --cases code\eval\cases\smoke_eval.jsonl --retrieval-only --compare basic,enhanced,enhanced_no_rerank --top-k 5
```

可选 LLM Judge：

```powershell
python code\eval\run_eval.py --cases code\eval\cases\smoke_eval.jsonl --top-k 5 --retrieval-mode enhanced --enable-judge --max-cases 2
```

报告输出到：

```text
code/eval_reports/
```

## 主要配置

核心配置在 `code/config.py`：

| 配置项 | 默认值 | 说明 |
| --- | --- | --- |
| `parser_name` | `docling` | 文档解析器 |
| `parser_mode` | `docling_no_ocr` | 默认不开 OCR |
| `docling_do_table_structure` | `False` | 默认关闭表格结构识别，提升解析速度 |
| `chunk_strategy` | `docling_hybrid_v1` | Docling HybridChunker |
| `chunk_max_tokens` | `1024` | chunk tokenizer 上限 |
| `embedding_provider` | `siliconflow` | 默认调用硅基流动 embedding API |
| `embedding_model` | `BAAI/bge-m3` | embedding 模型 |
| `embedding_dimension` | `1024` | 向量维度 |
| `qdrant_collection_name` | `finance_docs` | Qdrant collection |
| `retrieval_mode` | `enhanced` | 增强检索模式 |
| `rerank_model` | `BAAI/bge-reranker-v2-m3` | rerank 模型 |
| `llm_model` | `kimi-k2.5` | 生成模型 |
| `context_max_chars` | `8000` | 注入 prompt 的上下文长度上限 |

## 评估指标

当前自定义评估体系覆盖：

- Hit Rate@K
- Context Precision@K
- Context Recall@K
- F1@K
- MRR@K
- NDCG@K
- MAP@K
- Claim Recall
- Numeric Accuracy
- Citation / Attribution Accuracy
- Abstention Accuracy
- 可选 LLM Judge 的 Faithfulness 和 Answer Relevance
- retrieval / generation / total latency

## GitHub 上传建议

建议上传：

- `code/`
- `README.md`
- `requirements.txt`
- `.gitignore`
- 评估代码和人工评估集

不建议上传：

- `data/`
- `docs/`
- `code/api_key.txt`
- `code/siliconflow_api_key.txt`
- `code/qdrant_storage/`
- `code/index_manifests/`
- `code/docling_cache/`
- `code/ingestion_reports/`
- `code/eval_reports/`
- `__pycache__/`

## 当前定位

这是一个学习型但工程化程度较高的 RAG 项目，重点不只是“能问答”，而是覆盖了更完整的 RAG 生命周期：

1. 文档解析与结构化 chunk
2. 向量索引与缓存复用
3. 混合检索与 rerank
4. 金融场景 prompt 与引用约束
5. 可重复运行的评估体系
