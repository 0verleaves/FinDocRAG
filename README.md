# FinDocRAG

FinDocRAG 是一个面向 **金融长文档 PDF** 的 RAG 智能问答系统。项目以命令行方式运行，支持金融 PDF 解析、结构化 chunk、向量索引、混合检索、Reranker 重排序、上下文压缩、引用来源展示和自定义评估。

> 本项目用于 RAG 工程学习与实验，不构成任何投资建议。

## 项目简介

* 面向年报、招股说明书、研报、政策文件等金融长 PDF；
* 使用 Docling 解析 PDF，并基于 `HybridChunker` + 自定义规则进行 chunk 质量治理；
* 使用 BGE-M3 生成 dense embedding，并将向量数据存储在 Qdrant；
* 查询阶段采用规则型 Query Rewrite、Dense + BM25 双路召回、RRF 融合、启发式排序和 BGE Reranker 提升召回质量；
* 使用 Kimi 或 DeepSeek 基于检索上下文生成答案，并返回文件名、页码、标题路径和 chunk_id 等来源信息；
* 在 100 条金融端到端 QA 评估中，相比 Dense-only baseline，完整 RAG 将 Hit Rate@5 从 84.0% 提升到 97.9%，NDCG@5 从 72.3% 提升到 93.3%，数值准确率从 69.3% 提升到 82.5%。

## 项目背景

金融长文档通常包含大量表格、章节标题、页码、财务指标、指标口径和跨页内容。相比普通短文本知识库，金融 PDF RAG 更容易遇到以下问题：

* PDF 解析慢，且表格和页码结构容易丢失；
* chunk 质量不稳定，过短、过长或噪声文本会影响检索；
* 单纯向量检索容易漏掉精确关键词、公司名、财务指标和年份；
* 回答中容易出现数字口径错误、引用来源不清晰或无依据生成；
* RAG 效果需要通过检索、生成、引用归因和数值准确性等多维指标评估。

FinDocRAG 围绕这些问题实现了一条可运行、可评估、可迭代优化的金融长文档 RAG 链路。

## 核心能力

### 文档处理

* 递归扫描 `data/` 目录下的 PDF 文档；
* 使用 Docling `DocumentConverter` 解析 PDF；
* 支持 Docling 解析缓存，减少重复解析成本；
* 使用 Docling `HybridChunker` 生成结构化 chunk；
* 对 chunk 进行质量治理，包括过短 chunk 处理、噪声过滤、长 chunk 二次切分和表格类 chunk 标注；
* 基于 manifest 校验和 chunk cache 实现索引复用与增量更新。

### 检索增强

* 使用 BGE-M3 生成 1024 维 dense embedding；
* 使用 Qdrant 存储向量数据；
* 支持面向金融问题的规则型 Query Rewrite，从查询中提取公司、财务指标、年份等信号，生成多个扩展 query；
* 支持 Dense 向量检索与 BM25 关键词检索双路召回；
* 使用 RRF 对多路检索结果进行融合；
* 基于 metadata 和 query signal 进行启发式排序调整；
* 使用 BGE Reranker 对候选 chunk 进行重排序；
* 对最终上下文进行去重、近似去重、相邻合并、压缩和长度控制。

### 问答生成

* 默认使用 Moonshot Kimi `kimi-k2.5` 生成答案；
* 可切换到 DeepSeek `deepseek-v4-flash`；
* 使用面向金融问答场景的 Prompt 模板，约束模型基于检索上下文回答；
* 基于 chunk metadata 展示文件名、页码、文档类型、标题路径和 chunk_id；
* 支持命令行直接问答、查看检索上下文、切换检索模式和关闭 rerank。

### 评估分析

* 支持 retrieval-only 检索评估；
* 支持端到端 QA 评估；
* 支持 dense-only、enhanced、enhanced-no-rerank、full RAG 等不同方案对比；
* 支持可选 LLM Judge；
* 评估指标覆盖检索质量、上下文质量、答案质量、引用归因、数值准确性和拒答效果。

## 技术栈

| 模块        | 当前实现                                                     |
| --------- | -------------------------------------------------------- |
| 运行方式      | Python CLI                                               |
| 文档类型      | PDF                                                      |
| 文档解析      | Docling `DocumentConverter`                              |
| 文本切分      | Docling `HybridChunker` + 自定义 chunk 质量治理                 |
| Embedding | SiliconFlow `BAAI/bge-m3`，1024 维 dense embedding         |
| 向量数据库     | Qdrant local mode                                        |
| 关键词检索     | LangChain `BM25Retriever` / `rank-bm25`                  |
| 检索融合      | RRF                               |
| Reranker  | SiliconFlow `BAAI/bge-reranker-v2-m3`                    |
| LLM       | Moonshot Kimi `kimi-k2.5` / DeepSeek `deepseek-v4-flash` |
| Prompt    | 面向金融问答场景的 Prompt 模板                                      |
| 评估        | 自定义 RAG 评估脚本，可选 LLM Judge                                |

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
   +-------------------------------+
   |                               |
   v                               v
BGE-M3 dense embedding          BM25 关键词索引
   |                               |
   v                               |
Qdrant local mode                  |
   |                               |
   +---------------+---------------+
                   |
                   v
        检索索引 / 关键词索引

用户问题
   |
   v
规则型 Query Rewrite
   |
   v
原始 query + 扩展 query
   |
   v
Dense 检索 + BM25 检索
   |
   v
RRF 排序融合
   |
   v
metadata / query signal 启发式排序
   |
   v
BGE Reranker 重排序
   |
   v
上下文去重、合并、压缩
   |
   v
金融问答 Prompt 模板
   |
   v
Kimi / DeepSeek 生成答案
   |
   v
答案 + 文件名 / 页码 / chunk_id
```

## RAG 流程

### 1. 离线索引构建

1. 扫描 `data/` 目录下的 PDF 文件。
2. 使用 Docling 解析 PDF，并读取或写入 Docling 解析缓存。
3. 使用 Docling `HybridChunker` 生成初始 chunk。
4. 对 chunk 做质量治理，过滤噪声、处理过短 chunk、二次切分长 chunk。
5. 调用 BGE-M3 Embedding API 生成 dense embedding。
6. 将向量和 chunk metadata 写入 Qdrant。

### 2. 在线检索与重排序

1. 用户输入问题。
2. 系统执行规则型 Query Rewrite，生成原始 query 与多个扩展 query。
3. 基于多个 query 执行 Dense 向量检索和 BM25 关键词检索。
4. 使用 RRF 对多路召回结果进行排序融合。
5. 基于 metadata 和 query signal 进行启发式排序调整。
6. 使用 BGE Reranker 对候选 chunk 重排序。

### 3. 上下文组装与答案生成

1. 对最终 chunk 做上下文组装、去重、压缩和长度控制。
2. 将上下文注入金融问答 Prompt。
3. 调用 Kimi 或 DeepSeek 生成答案。
4. 基于 chunk metadata 展示文件名、页码、文档类型、标题路径和 chunk_id。

### 4. 评估反馈

1. 使用自定义评估脚本评估检索效果、生成质量、引用归因、数值准确性和拒答效果。

简化链路：

```text
PDF 解析
→ Chunk 质量治理
→ 规则型 Query Rewrite
→ Dense + BM25 双路召回
→ RRF 融合
→ Reranker 重排序
→ 上下文组装
→ LLM 生成答案
→ 来源展示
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
│   │   ├── embeddings.py               # SiliconFlow / 本地 HuggingFace embedding
│   │   ├── index_construction.py       # Qdrant、manifest、chunk cache
│   │   ├── retrieval_optimization.py   # Dense 检索、BM25、RRF、rerank 编排
│   │   ├── retrieval_filters.py        # 噪声过滤与启发式排序调整
│   │   ├── query_processing.py         # 规则型 query rewrite
│   │   ├── rerank.py                   # BGE Reranker 调用
│   │   ├── context_assembly.py         # 上下文去重、压缩、排序
│   │   ├── generation_integration.py   # Kimi / DeepSeek 生成与 Prompt 模板
│   │   └── ingestion/                  # Docling loader、cache、文档分类
│   └── eval/
│       ├── run_eval.py                 # 评估入口
│       ├── metrics.py                  # 检索、生成、引用、数值、拒答指标
│       ├── judge.py                    # 可选 LLM Judge
│       ├── reporting.py                # JSON / Markdown 报告
│       └── cases/                      # JSONL 评估集
├── data/                               # 本地 PDF 知识库，运行时读取
├── requirements.txt                    # 依赖入口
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

### 1. 创建虚拟环境

Windows PowerShell：

```powershell
python -m venv .venv
.venv\Scripts\activate
```

Linux / macOS：

```bash
python -m venv .venv
source .venv/bin/activate
```

### 2. 安装依赖

```bash
python -m pip install -r requirements.txt
```

主要依赖包括：

* `docling`
* `langchain`
* `langchain-community`
* `langchain-qdrant`
* `qdrant-client`
* `rank-bm25`
* `openai`
* `sentence-transformers`

## API Key 配置

项目默认调用外部模型 API：

| 环境变量                  | 用途                              |
| --------------------- | ------------------------------- |
| `SILICONFLOW_API_KEY` | BGE-M3 Embedding 和 BGE Reranker |
| `MOONSHOT_API_KEY`    | 默认 Kimi 生成模型                    |
| `DEEPSEEK_API_KEY`    | 可选 DeepSeek 生成模型                |

Windows PowerShell：

```powershell
$env:SILICONFLOW_API_KEY="your_siliconflow_api_key"
$env:MOONSHOT_API_KEY="your_moonshot_api_key"
$env:DEEPSEEK_API_KEY="your_deepseek_api_key"
```

Linux / macOS：

```bash
export SILICONFLOW_API_KEY="your_siliconflow_api_key"
export MOONSHOT_API_KEY="your_moonshot_api_key"
export DEEPSEEK_API_KEY="your_deepseek_api_key"
```

代码中保留了本地 key 文件读取能力，例如：

```text
code/siliconflow_api_key.txt
code/api_key.txt
code/deepseek_api_key.txt
```

这些文件仅建议用于本地开发，并应保持在 `.gitignore` 中。

## 快速开始

### 1. 查看 CLI 参数

```bash
python code/main.py --help
```

### 2. 构建知识库索引

将 PDF 文件放入 `data/` 目录后运行：

```bash
python code/main.py --build-index --parser-mode docling_no_ocr
```

小样本测试：

```bash
python code/main.py --build-index --limit 1 --parser-mode docling_no_ocr
```

只处理指定文件：

```bash
python code/main.py --build-index --file "中电港招股说明书.pdf" --parser-mode docling_no_ocr
```

项目基于 manifest 校验和 chunk cache 实现索引复用与增量更新。当文档和关键配置未变化时，系统会尽量复用已有解析结果、chunk 和向量索引，减少重复计算成本。

### 3. 命令行问答

```bash
python code/main.py --ask "中电港近三年的主营业务毛利率情况如何？变化原因是什么？" --top-k 10 --no-stream
```

查看进入回答链路的检索上下文：

```bash
python code/main.py --ask "中电港近三年的主营业务毛利率情况如何？变化原因是什么？" --top-k 10 --show-context --no-stream
```

使用基础检索：

```bash
python code/main.py --ask "问题内容" --retrieval-mode basic --no-stream
```

使用增强检索但关闭 rerank：

```bash
python code/main.py --ask "问题内容" --retrieval-mode enhanced --no-rerank --no-stream
```

切换到 DeepSeek 生成模型：

```bash
python code/main.py --ask "问题内容" --llm-provider deepseek --llm-model deepseek-v4-flash --no-stream
```

## 常用参数

| 参数                                         | 说明                      |
| ------------------------------------------ | ----------------------- |
| `--build-index`                            | 构建或复用 chunk 与 Qdrant 索引 |
| `--no-index`                               | 只解析和切分文档，不写入 Qdrant     |
| `--ask`                                    | 提出一个问题并返回答案             |
| `--top-k`                                  | 控制问答时使用的检索结果数量          |
| `--show-context`                           | 输出进入回答链路的检索上下文          |
| `--retrieval-mode basic/enhanced`          | 切换基础检索或增强检索             |
| `--no-rerank`                              | 在 enhanced 模式下关闭 rerank |
| `--no-stream`                              | 关闭流式输出                  |
| `--limit`                                  | 限制处理的 PDF 数量            |
| `--offset`                                 | 跳过前 N 个匹配 PDF           |
| `--file`                                   | 只处理匹配文件名或路径的 PDF        |
| `--parser-mode docling_no_ocr/docling_ocr` | 切换 Docling 解析模式         |

## 生成文档解析报告

只生成 ingestion report，不构建索引：

```bash
python code/ingestion_report.py --limit 3 --no-index --parser-mode docling_no_ocr
```

针对单个 PDF 生成报告：

```bash
python code/ingestion_report.py --file "中电港招股说明书.pdf" --no-index --parser-mode docling_no_ocr
```

报告默认输出到：

```text
code/ingestion_reports/
```

## 运行评估

查看评估脚本参数：

```bash
python code/eval/run_eval.py --help
```

### 检索评估

```bash
python code/eval/run_eval.py --cases code/eval/cases/smoke_eval.jsonl --retrieval-only --top-k 5 --retrieval-mode enhanced
```

### 端到端问答评估

```bash
python code/eval/run_eval.py --cases code/eval/cases/finance_eval_v1.jsonl --top-k 5 --retrieval-mode enhanced --no-stream
```

### 对比不同检索模式

```bash
python code/eval/run_eval.py --cases code/eval/cases/smoke_eval.jsonl --retrieval-only --compare basic,enhanced,enhanced_no_rerank --top-k 5
```

### 启用 LLM Judge

```bash
python code/eval/run_eval.py --cases code/eval/cases/smoke_eval.jsonl --top-k 5 --retrieval-mode enhanced --enable-judge --max-cases 2
```

### 使用 DeepSeek 做端到端评估

```bash
python code/eval/run_eval.py --cases code/eval/cases/smoke_eval.jsonl --top-k 5 --llm-provider deepseek --llm-model deepseek-v4-flash --max-cases 2 --no-stream
```

评估报告默认输出到：

```text
code/eval_reports/
```

## 实验设置

实验设置：

| 项目        | 设置                                      |
| --------- | --------------------------------------- |
| 评估集       | `code/eval/cases/finance_eval_v1.jsonl` |
| 样本规模      | 100 条端到端 QA                             |
| 对比组       | `dense_only` vs `full_rag`              |
| top-k     | 5                                       |
| 生成 LLM    | `deepseek-v4-flash`                     |
| LLM Judge | `deepseek-v4-flash`                     |
| 完成情况      | 200 个 experiment-case 组合完成，0 个失败        |

### 对比组说明

| 对比组          | 说明                                                                           |
| ------------ | ---------------------------------------------------------------------------- |
| `dense_only` | 基础 dense 向量检索 baseline，用于观察仅依赖语义向量召回时的检索和生成效果                                |
| `full_rag`   | 完整 RAG 流程，包含规则型 Query Rewrite、Dense + BM25 双路召回、RRF 融合、BGE Reranker 和上下文组装 |

> 说明：评估结果依赖具体文档集、问题集、模型服务、Prompt 和 Judge 口径，不代表通用金融问答能力。

## 实验结果

### 效果指标

| 指标                            | Dense-only | Full RAG |      提升 |
| ----------------------------- | ---------: | -------: | ------: |
| Hit Rate@5                    |     0.8404 |   0.9787 | +0.1383 |
| Precision@5                   |     0.2723 |   0.3426 | +0.0702 |
| Recall@5                      |     0.8369 |   0.9734 | +0.1365 |
| LLM Context Precision         |     0.6889 |   0.8492 | +0.1603 |
| LLM Context Recall            |     0.7714 |   0.8421 | +0.0707 |
| MRR@5                         |     0.6936 |   0.9282 | +0.2346 |
| NDCG@5                        |     0.7234 |   0.9334 | +0.2100 |
| MAP@5                         |     0.6878 |   0.9246 | +0.2369 |
| Claim Recall                  |     0.6232 |   0.6782 | +0.0550 |
| Numeric Accuracy              |     0.6927 |   0.8250 | +0.1323 |
| Citation Attribution Accuracy |     0.5546 |   0.7132 | +0.1586 |
| Abstention Accuracy           |     1.0000 |   1.0000 |  0.0000 |
| Faithfulness                  |     0.9600 |   0.9700 | +0.0100 |
| Answer Relevance              |     0.9700 |   0.9740 | +0.0040 |

在该评估口径下，完整 RAG 相比 Dense-only baseline：

* Hit Rate@5 从 84.0% 提升到 97.9%；
* NDCG@5 从 72.3% 提升到 93.3%；
* 数值准确率从 69.3% 提升到 82.5%；
* 引用归因准确率从 55.5% 提升到 71.3%。

### 性能与成本

| 指标                     | Dense-only | Full RAG |       差异 |
| ---------------------- | ---------: | -------: | -------: |
| Avg Retrieval Latency  |     305 ms |  2153 ms | +1848 ms |
| Avg Generation Latency |    3981 ms |  4377 ms |  +396 ms |
| Avg Total Latency      |    4286 ms |  6530 ms | +2244 ms |
| Embedding API Calls    |       1.00 |     3.33 |    +2.33 |
| Rerank API Calls       |       0.00 |     1.00 |    +1.00 |
| Rewrite Query Count    |       1.00 |     3.33 |    +2.33 |
| Final Context Chars    |       3309 |     2429 |     -880 |

完整 RAG 显著提升了检索质量、上下文质量、数值准确性和引用归因准确率，但代价是平均总延迟增加约 2.24 秒，并额外引入 embedding、query rewrite 和 rerank API 调用成本。

## 主要配置

核心配置位于：

```text
code/config.py
```

| 配置项                          | 默认值                         | 说明                                     |
| ---------------------------- | --------------------------- | -------------------------------------- |
| `data_path`                  | `data/`                     | PDF 知识库目录                              |
| `parser_name`                | `docling`                   | 文档解析器                                  |
| `parser_mode`                | `docling_no_ocr`            | 默认 Docling 无 OCR 模式                    |
| `docling_do_table_structure` | `True`                      | 开启 Docling 表格结构识别                      |
| `chunk_strategy`             | `docling_hybrid_quality_v4` | Docling chunk + chunk 质量治理             |
| `chunk_max_tokens`           | `1024`                      | chunk tokenizer 上限                     |
| `embedding_provider`         | `siliconflow`               | 默认调用 SiliconFlow Embedding API         |
| `embedding_model`            | `BAAI/bge-m3`               | Embedding 模型                           |
| `embedding_dimension`        | `1024`                      | dense embedding 维度                     |
| `qdrant_collection_name`     | `finance_docs`              | Qdrant collection                      |
| `retrieval_mode`             | `enhanced`                  | 默认增强检索                                 |
| `retrieval_dense_k`          | `8`                         | Dense 向量检索召回数量                         |
| `retrieval_bm25_k`           | `8`                         | BM25 关键词检索召回数量                         |
| `retrieval_candidate_k`      | `30`                        | rerank 前候选数量                           |
| `rerank_model`               | `BAAI/bge-reranker-v2-m3`   | Reranker 模型                            |
| `llm_provider`               | `moonshot`                  | 生成模型服务商，可选 `moonshot` / `deepseek`     |
| `llm_model`                  | `kimi-k2.5`                 | 默认生成模型                                 |
| `llm_thinking_enabled`       | `False`                     | DeepSeek 等支持 thinking 的模型是否开启 thinking |
| `context_top_n`              | `4`                         | 进入上下文组装的结果数量                           |
| `context_max_chars`          | `8000`                      | 注入 Prompt 的上下文长度上限                     |

## 项目亮点

* 面向金融长 PDF 的完整 RAG 工程链路；
* 使用 Docling 解析金融 PDF，并通过本地缓存减少重复解析成本；
* 在 Docling `HybridChunker` 基础上实现 chunk 质量治理；
* 基于 manifest 校验和 chunk cache 实现索引复用与增量更新；
* 实现规则型 Query Rewrite，生成扩展 query 以提升召回覆盖率；
* 使用 Dense 向量检索与 BM25 关键词检索双路召回，并通过 RRF 进行排序融合；
* 接入 BGE Reranker 对候选 chunk 进行重排序；
* 实现上下文去重、近似去重、相邻合并、压缩和长度控制；
* 设计金融问答 Prompt，约束模型基于检索上下文回答，并返回来源信息；
* 基于 chunk metadata 展示文件名、页码、文档类型、标题路径和 chunk_id；
* 提供自定义评估脚本，覆盖检索、生成、引用归因、数值准确性和拒答效果；
* 在 100 条金融 QA 评估中，相比 Dense-only baseline，完整 RAG 在 Hit Rate@5、NDCG@5、数值准确率和引用归因准确率上均取得提升。

## 注意事项

* 如果公开仓库，建议不要提交原始金融 PDF、缓存文件、向量索引文件和真实评估报告中的敏感信息；
* Docling 表格结构识别可能增加解析耗时，大文档首次解析和首次向量化可能较慢。
