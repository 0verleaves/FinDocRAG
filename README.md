# FinDocRAG

`FinDocRAG` 是一个 **基于 RAG 的金融长文档智能问答系统**。项目面向金融长文档 PDF，当前以命令行方式运行，支持本地文档解析缓存、本地 chunk cache、本地 Qdrant 向量数据存储，以及通过外部模型 API 完成 Embedding、Reranker 和 LLM 生成。

> 本项目用于 RAG 工程学习与实验，不构成任何投资建议。

## 项目简介

FinDocRAG 主要解决金融长文档问答中的几个工程问题：

- 如何解析年报、招股书、研报、政策文件等长 PDF；
- 如何把解析结果切分成适合检索的 chunk；
- 如何构建可复用的本地向量索引；
- 如何结合 Dense 向量检索、BM25 关键词检索、RRF 排序融合和 BGE Reranker 提升召回质量；
- 如何用面向金融问答场景的 Prompt 模板约束模型基于检索上下文回答；
- 如何通过自定义评估脚本观察检索、生成、引用归因、数值准确性和拒答效果。

## 项目背景

金融长文档通常包含大量表格、章节标题、页码、指标口径和跨页内容。相比短文本知识库，金融 PDF RAG 更容易遇到解析慢、chunk 质量不稳定、检索噪声高、数字口径容易丢失、回答来源不清晰等问题。

本项目围绕这些问题实现了一条可运行的金融 RAG 链路，适合作为 RAG 学习和工程实践基础。

## 核心功能

- PDF 文档递归扫描与 Docling 解析；
- Docling 解析缓存，减少重复解析成本；
- 基于 Docling `HybridChunker` 的结构化 chunk；
- 自定义 chunk 质量治理，包括过短 chunk 处理、噪声过滤、长 chunk 二次切分和表格类 chunk 标注；
- 默认调用硅基流动 `BAAI/bge-m3` Embedding API 生成 1024 维 dense embedding；
- 使用 Qdrant local mode 存储向量数据；
- Dense 向量检索与 BM25 关键词检索双路召回；
- 使用 RRF 对多路召回结果进行排序融合；
- 基于元数据与查询信号的启发式排序调整；
- 默认调用硅基流动 `BAAI/bge-reranker-v2-m3` 进行重排序；
- 上下文去重、近似去重、噪声过滤、相邻合并、压缩和长度控制；
- 使用 Moonshot Kimi `kimi-k2.5` 生成答案；
- 基于 chunk metadata 的来源展示与引用提示；
- 自定义 RAG 评估脚本，支持检索评估、端到端问答评估和可选 LLM Judge。

## 技术栈

| 模块 | 当前实现 |
| --- | --- |
| 运行方式 | Python CLI |
| 文档类型 | PDF |
| 文档解析 | Docling `DocumentConverter` |
| 文本切分 | Docling `HybridChunker` + 自定义 chunk 质量治理 |
| Embedding | 硅基流动 API，`BAAI/bge-m3`，1024 维 dense embedding |
| 向量数据库 | Qdrant local mode |
| 关键词检索 | LangChain `BM25Retriever` / `rank-bm25` |
| 排序融合 | RRF，Reciprocal Rank Fusion |
| Reranker | 硅基流动 `BAAI/bge-reranker-v2-m3` |
| LLM | Moonshot Kimi `kimi-k2.5` |
| Prompt | 面向金融问答场景的 Prompt 模板 |
| 评估 | 项目自定义评估脚本，可选 LLM Judge |

## 系统架构

```text
data/*.pdf
   |
   v
Docling DocumentConverter
   |
   v
Docling HybridChunker
   |
   v
Chunk 质量治理
   |
   +------------------------------+
   |                              |
   v                              v
BGE-M3 dense embedding API     BM25 关键词索引
   |                              |
   v                              |
Qdrant local mode                |
   |                              |
   +--------------+---------------+
                  v
Dense 向量检索 / BM25 关键词检索
                  |
                  v
RRF 排序融合
                  |
                  v
基于元数据的启发式排序调整
                  |
                  v
BGE Reranker 重排序
                  |
                  v
上下文组装、去重、压缩
                  |
                  v
面向金融问答场景的 Prompt 模板
                  |
                  v
Kimi 生成答案
```

## RAG 流程

1. 扫描 `data/` 目录下的 PDF 文件。
2. 使用 Docling 解析 PDF，并根据配置读取或写入 Docling 解析缓存。
3. 使用 Docling `HybridChunker` 生成初始 chunk。
4. 对 chunk 做质量治理，减少过短文本、噪声文本和超长文本对检索的影响。
5. 调用硅基流动 BGE-M3 Embedding API 生成 dense embedding。
6. 将向量和 chunk metadata 写入 Qdrant local mode。
7. 查询时执行 Dense 向量检索和 BM25 关键词检索两路召回。
8. 使用 RRF 对多路召回结果进行排序融合。
9. 使用基于元数据与查询信号的启发式排序调整优化候选 chunk 顺序。
10. 使用 BGE Reranker 对候选 chunk 重排序。
11. 对最终 chunk 做上下文组装、去重、压缩和长度控制。
12. 将上下文注入面向金融问答场景的 Prompt 模板。
13. 调用 Kimi 生成答案。
14. 基于 chunk metadata 展示文件名、页码、文档类型、标题路径和 chunk_id 等来源信息。
15. 使用自定义评估脚本评估检索和生成效果。

简化流程：

```text
Dense 向量检索 / BM25 关键词检索
→ RRF 排序融合
→ BGE Reranker 重排序
→ 上下文组装
→ LLM 生成答案
```

## 项目结构

```text
.
├── code/
│   ├── main.py                         # CLI 主入口：构建索引、问答
│   ├── config.py                       # RAG 配置
│   ├── ingestion_report.py             # 文档解析与 chunk 报告入口
│   ├── qa_smoke_test.py                # 问答 smoke test
│   ├── retrieval_debug.py              # 检索调试入口
│   ├── rag_modules/
│   │   ├── data_preparation.py         # PDF 加载、Docling chunk、统计
│   │   ├── chunk_quality.py            # chunk 质量治理
│   │   ├── embeddings.py               # 硅基流动 / 本地 HuggingFace embedding
│   │   ├── index_construction.py       # Qdrant、manifest、chunk cache
│   │   ├── retrieval_optimization.py   # Dense 检索、BM25、RRF、rerank 编排
│   │   ├── retrieval_filters.py        # 噪声过滤与启发式排序调整
│   │   ├── query_processing.py         # 规则型 query expansion
│   │   ├── rerank.py                   # BGE Reranker 调用
│   │   ├── context_assembly.py         # 上下文去重、压缩、排序
│   │   ├── generation_integration.py   # Kimi 生成与 Prompt 模板
│   │   └── ingestion/                  # Docling loader、cache、文档分类
│   └── eval/
│       ├── run_eval.py                 # 评估入口
│       ├── metrics.py                  # 检索、生成、引用、数值、拒答指标
│       ├── judge.py                    # 可选 LLM Judge
│       ├── reporting.py                # JSON / Markdown 报告
│       └── cases/                      # JSONL 评估集
├── data/                               # 本地 PDF 知识库，运行时读取
├── requirements.txt                    # 依赖入口，引用 code/requirements.txt
└── README.md
```

以下目录属于运行生成内容或本地缓存，不是核心源码模块：

```text
code/qdrant_storage/
code/index_manifests/
code/docling_cache/
code/ingestion_reports/
code/eval_reports/
code/eval/judge_cache/
```

## 环境配置

项目当前推荐使用已配置的 Python 解释器：

```powershell
D:\uv\envs\cook-rag\Scripts\python.exe
```

安装依赖：

```powershell
D:\uv\envs\cook-rag\Scripts\python.exe -m pip install -r requirements.txt
```

主要依赖包括：

- `docling`
- `langchain`
- `langchain-community`
- `langchain-qdrant`
- `qdrant-client`
- `rank-bm25`
- `openai`
- `sentence-transformers`

## API Key 配置

项目默认调用外部模型 API：

- `SILICONFLOW_API_KEY`：用于 BGE-M3 Embedding 和 BGE Reranker；
- `MOONSHOT_API_KEY`：用于 Kimi 生成答案。

推荐通过环境变量配置：

```powershell
$env:SILICONFLOW_API_KEY="你的硅基流动 API Key"
$env:MOONSHOT_API_KEY="你的 Moonshot API Key"
```

不要把真实 API Key 写入 README 或提交到 Git 仓库。

代码中也保留了本地 key 文件读取能力，例如 `code/siliconflow_api_key.txt` 和 `code/api_key.txt`，但这些文件应只用于本地开发，并保持在 `.gitignore` 中。

## 运行方法

查看主入口参数：

```powershell
D:\uv\envs\cook-rag\Scripts\python.exe code\main.py --help
```

常用参数：

| 参数 | 说明 |
| --- | --- |
| `--build-index` | 构建或复用 chunk 与 Qdrant 索引 |
| `--no-index` | 只解析和切分文档，不写入 Qdrant |
| `--ask` | 提出一个问题并返回答案 |
| `--top-k` | 控制问答时使用的检索结果数量 |
| `--show-context` | 输出进入回答链路的检索上下文 |
| `--retrieval-mode basic/enhanced` | 切换基础检索或增强检索 |
| `--no-rerank` | 在 enhanced 模式下关闭 rerank |
| `--no-stream` | 关闭流式输出 |
| `--limit` | 限制处理的 PDF 数量 |
| `--offset` | 跳过前 N 个匹配 PDF |
| `--file` | 只处理匹配文件名或路径的 PDF |
| `--parser-mode docling_no_ocr/docling_ocr` | 切换 Docling 解析模式 |

## 知识库构建

将 PDF 文档放入 `data/` 目录。

小样本构建：

```powershell
D:\uv\envs\cook-rag\Scripts\python.exe code\main.py --build-index --limit 1 --parser-mode docling_no_ocr
```

全量构建：

```powershell
D:\uv\envs\cook-rag\Scripts\python.exe code\main.py --build-index --parser-mode docling_no_ocr
```

只处理某个文件：

```powershell
D:\uv\envs\cook-rag\Scripts\python.exe code\main.py --build-index --file "中电港招股说明书.pdf" --parser-mode docling_no_ocr
```

项目基于 manifest 校验和 chunk cache 实现索引复用与增量更新，避免在配置和文档未变化时重复解析、切分和向量化；向量数据存储在 Qdrant local mode 中。

## 命令行问答

直接提问：

```powershell
D:\uv\envs\cook-rag\Scripts\python.exe code\main.py --ask "中电港近三年的主营业务毛利率情况如何？变化原因是什么？" --top-k 10 --no-stream
```

查看检索上下文：

```powershell
D:\uv\envs\cook-rag\Scripts\python.exe code\main.py --ask "中电港近三年的主营业务毛利率情况如何？变化原因是什么？" --top-k 10 --show-context --no-stream
```

使用基础检索：

```powershell
D:\uv\envs\cook-rag\Scripts\python.exe code\main.py --ask "问题内容" --retrieval-mode basic --no-stream
```

使用增强检索但关闭 rerank：

```powershell
D:\uv\envs\cook-rag\Scripts\python.exe code\main.py --ask "问题内容" --retrieval-mode enhanced --no-rerank --no-stream
```

## 文档解析与 chunk 报告

只生成 ingestion report，不构建索引：

```powershell
D:\uv\envs\cook-rag\Scripts\python.exe code\ingestion_report.py --limit 3 --no-index --parser-mode docling_no_ocr
```

针对单个 PDF 生成报告：

```powershell
D:\uv\envs\cook-rag\Scripts\python.exe code\ingestion_report.py --file "中电港招股说明书.pdf" --no-index --parser-mode docling_no_ocr
```

报告会输出到 `code/ingestion_reports/`。

## 评估方法

项目提供自定义评估入口：

```powershell
D:\uv\envs\cook-rag\Scripts\python.exe code\eval\run_eval.py --help
```

快速检索评估：

```powershell
D:\uv\envs\cook-rag\Scripts\python.exe code\eval\run_eval.py --cases code\eval\cases\smoke_eval.jsonl --retrieval-only --top-k 5 --retrieval-mode enhanced
```

端到端问答评估：

```powershell
D:\uv\envs\cook-rag\Scripts\python.exe code\eval\run_eval.py --cases code\eval\cases\finance_eval_v1.jsonl --top-k 5 --retrieval-mode enhanced --no-stream
```

对比不同检索模式：

```powershell
D:\uv\envs\cook-rag\Scripts\python.exe code\eval\run_eval.py --cases code\eval\cases\smoke_eval.jsonl --retrieval-only --compare basic,enhanced,enhanced_no_rerank --top-k 5
```

启用可选 LLM Judge：

```powershell
D:\uv\envs\cook-rag\Scripts\python.exe code\eval\run_eval.py --cases code\eval\cases\smoke_eval.jsonl --top-k 5 --retrieval-mode enhanced --enable-judge --max-cases 2
```

评估报告输出到 `code/eval_reports/`。

当前仓库尚未提供稳定 benchmark 结果，实验结果建议以本地评估报告为准。

## 主要配置

核心配置位于 `code/config.py`。

| 配置项 | 当前默认值 | 说明 |
| --- | --- | --- |
| `data_path` | `data/` | PDF 知识库目录 |
| `parser_name` | `docling` | 文档解析器 |
| `parser_mode` | `docling_no_ocr` | 默认 Docling 无 OCR 模式 |
| `docling_do_table_structure` | `True` | 开启 Docling 表格结构识别 |
| `chunk_strategy` | `docling_hybrid_quality_v4` | Docling chunk + chunk 质量治理 |
| `chunk_max_tokens` | `1024` | chunk tokenizer 上限 |
| `embedding_provider` | `siliconflow` | 默认调用硅基流动 Embedding API |
| `embedding_model` | `BAAI/bge-m3` | Embedding 模型 |
| `embedding_dimension` | `1024` | dense embedding 维度 |
| `qdrant_collection_name` | `finance_docs` | Qdrant collection |
| `retrieval_mode` | `enhanced` | 默认增强检索 |
| `retrieval_dense_k` | `8` | Dense 向量检索召回数量 |
| `retrieval_bm25_k` | `8` | BM25 关键词检索召回数量 |
| `retrieval_candidate_k` | `30` | rerank 前候选数量 |
| `rerank_model` | `BAAI/bge-reranker-v2-m3` | Reranker 模型 |
| `llm_model` | `kimi-k2.5` | 生成模型 |
| `context_top_n` | `4` | 进入上下文组装的结果数量 |
| `context_max_chars` | `8000` | 注入 Prompt 的上下文长度上限 |

## 项目亮点

- 面向金融长 PDF 的 Docling 解析与本地解析缓存；
- 在 Docling `HybridChunker` 基础上实现 chunk 质量治理；
- 基于 manifest 校验和 chunk cache 实现索引复用与增量更新；
- 使用 Dense 向量检索与 BM25 关键词检索双路召回，并通过 RRF 进行排序融合；
- 接入 BGE Reranker 对候选 chunk 做二次排序；
- 实现上下文去重、近似去重、压缩和长度控制；
- 设计面向金融问答场景的 Prompt 模板，约束模型基于检索上下文回答，并输出来源信息；
- 基于 chunk metadata 展示文件名、页码、文档类型、标题路径和 chunk_id，提升回答可追溯性；
- 提供自定义 RAG 评估脚本，用于观察检索、生成、引用归因、数值准确性和拒答效果。

## 后续优化方向

以下能力当前不应写成已实现功能，可以作为后续优化方向：

- 支持 Markdown、网页、Word、数据库、API 等多源文档加载；
- 引入 LLM Query Rewrite、HyDE、Query Decomposition、Step-back Query 或 Self-Query；
- 实现正式 Parent-Child Retriever 或多粒度 chunk 检索；
- 尝试 Qdrant 原生 sparse + dense hybrid 检索；
- 接入 RAGAS、DeepEval、TruLens 等评估框架；
- 增加 Web API 或前端页面；
- 增加更稳定的 benchmark 评估结果和实验报告；
- 增加更严格的 citation verification，而不仅是来源展示与引用提示。

## 注意事项

- API Key 应通过环境变量或本地忽略文件配置，不能提交到 Git。
- `code/qdrant_storage/`、`code/index_manifests/`、`code/docling_cache/`、`code/ingestion_reports/`、`code/eval_reports/` 都是运行生成内容或缓存目录。
- Docling 表格结构识别可能增加解析耗时，大文档首次解析和首次向量化可能较慢。
