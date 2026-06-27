import argparse
import logging
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

sys.path.append(str(Path(__file__).parent))

from config import DEFAULT_CONFIG, RAGConfig
from rag_modules import (
    DataPreparationModule,
    GenerationIntegrationModule,
    IndexConstructionModule,
    RetrievalOptimizationModule,
)
from rag_modules.chunk_quality import ChunkQualityConfig
from rag_modules.context_assembly import ContextAssemblyConfig
from rag_modules.rerank import RerankConfig


load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

API_KEY_FILE = Path(__file__).parent / "api_key.txt"
DEEPSEEK_API_KEY_FILE = Path(__file__).parent / "deepseek_api_key.txt"


def has_llm_api_key(config: RAGConfig) -> bool:
    if config.llm_provider == "moonshot":
        return has_api_key("MOONSHOT_API_KEY", Path(config.llm_api_key_file or API_KEY_FILE))
    if config.llm_provider == "deepseek":
        return has_api_key("DEEPSEEK_API_KEY", Path(config.llm_api_key_file or DEEPSEEK_API_KEY_FILE))
    return False


def has_api_key(env_name: str, key_file: Path) -> bool:
    if os.getenv(env_name):
        return True
    if not key_file.exists():
        return False

    content = key_file.read_text(encoding="utf-8").strip()
    if not content or "请在这里填写" in content:
        return False
    if content.startswith(f"{env_name}="):
        content = content.split("=", 1)[1].strip().strip('"').strip("'")
    return bool(content)


class RecipeRAGSystem:
    """RAG system entrypoint."""

    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        require_api_key: bool = True,
        limit: Optional[int] = None,
        offset: int = 0,
        file_filter: Optional[str] = None,
        parser_mode: Optional[str] = None,
        retrieval_mode: Optional[str] = None,
        rerank_enabled: Optional[bool] = None,
    ):
        self.config = config or DEFAULT_CONFIG
        if parser_mode is not None:
            self.config = replace(self.config, parser_mode=parser_mode)
        if retrieval_mode is not None:
            self.config = replace(self.config, retrieval_mode=retrieval_mode)
        if rerank_enabled is not None:
            self.config = replace(self.config, rerank_enabled=rerank_enabled)
        self.limit = limit
        self.offset = offset
        self.file_filter = file_filter
        self.data_module: Optional[DataPreparationModule] = None
        self.index_module: Optional[IndexConstructionModule] = None
        self.retrieval_module: Optional[RetrievalOptimizationModule] = None
        self.generation_module: Optional[GenerationIntegrationModule] = None

        if not Path(self.config.data_path).exists():
            raise FileNotFoundError(f"数据路径不存在: {self.config.data_path}")

        if require_api_key and not has_llm_api_key(self.config):
            if self.config.llm_provider == "deepseek":
                raise ValueError("请设置 DEEPSEEK_API_KEY 环境变量，或在 code/deepseek_api_key.txt 中填写。")
            raise ValueError("请设置 MOONSHOT_API_KEY 环境变量，或在 code/api_key.txt 中填写。")

    def initialize_system(self, include_generation: bool = True, include_index: bool = True):
        print("正在初始化 RAG 系统...")
        self.data_module = DataPreparationModule(
            self.config.data_path,
            limit=self.limit,
            offset=self.offset,
            file_filter=self.file_filter,
            parser_mode=self.config.parser_mode,
            docling_do_table_structure=self.config.docling_do_table_structure,
            docling_batch_size=self.config.docling_batch_size,
            docling_queue_max_size=self.config.docling_queue_max_size,
            docling_cache_enabled=self.config.docling_cache_enabled,
            docling_cache_path=self.config.docling_cache_path,
            chunk_tokenizer_model=self.config.chunk_tokenizer_model,
            chunk_max_tokens=self.config.chunk_max_tokens,
            chunk_quality_config=self._create_chunk_quality_config(),
        )
        if include_index:
            self.index_module = IndexConstructionModule(
                model_name=self.config.embedding_model,
                qdrant_path=self.config.qdrant_path,
                collection_name=self.config.qdrant_collection_name,
                manifest_path=self.config.index_manifest_path,
                chunk_cache_path=self.config.chunk_cache_path,
                embedding_provider=self.config.embedding_provider,
                embedding_dimension=self.config.embedding_dimension,
                embedding_device=self.config.embedding_device,
                embedding_base_url=self.config.embedding_base_url,
                embedding_api_key_file=self.config.embedding_api_key_file,
                embedding_timeout_seconds=self.config.embedding_timeout_seconds,
                embedding_max_retries=self.config.embedding_max_retries,
                embedding_retry_backoff_seconds=self.config.embedding_retry_backoff_seconds,
                batch_size=self.config.qdrant_batch_size,
            )

        if include_generation:
            self.generation_module = GenerationIntegrationModule(
                provider=self.config.llm_provider,
                model_name=self.config.llm_model,
                base_url=self.config.llm_base_url,
                api_key_file=self.config.llm_api_key_file,
                timeout_seconds=self.config.llm_timeout_seconds,
                max_retries=self.config.llm_max_retries,
                thinking_enabled=self.config.llm_thinking_enabled,
                max_tokens=self.config.max_tokens,
                context_max_chars=self.config.context_max_chars,
                context_assembly_config=self._create_context_assembly_config(),
            )
        print("系统初始化完成。")

    def build_knowledge_base(self, build_index: bool = True):
        if not self.data_module:
            raise ValueError("请先调用 initialize_system()。")
        if build_index and not self.index_module:
            raise ValueError("请先初始化索引模块。")

        build_start = time.perf_counter()
        cached_chunks_by_file = {}
        if build_index:
            print("\n正在扫描 PDF 文件 hash...")
            scan_start = time.perf_counter()
            source_signature = self.data_module.scan_sources()
            logger.info("Source scan completed in %.2fs", time.perf_counter() - scan_start)
            expected_source_manifest = self.index_module.build_expected_source_manifest(
                source_signature=source_signature,
                parser_name=self.config.parser_name,
                parser_mode=self.config.parser_mode,
                parser_options=self.data_module.parser_options,
                chunk_strategy=self.config.chunk_strategy,
                chunk_tokenizer_model=self.config.chunk_tokenizer_model,
                chunk_max_tokens=self.config.chunk_max_tokens,
                chunk_quality_config=self._chunk_quality_manifest_config(),
            )
            print("正在快速检查 Qdrant 索引 manifest...")
            vectorstore = self.index_module.load_reusable_index(expected_source_manifest)
            if vectorstore is not None:
                print("已复用现有 Qdrant 索引，并从 chunk cache 加载 BM25 文本。")
                chunks = self.index_module.load_chunk_cache()
                self.data_module.load_cached_chunks(chunks, source_signature)
                self.retrieval_module = self._create_retrieval_module(vectorstore, chunks)
                self._print_statistics()
                print("知识库构建完成。")
                logger.info("Knowledge base reused in %.2fs", time.perf_counter() - build_start)
                return
            cached_chunks_by_file = self.index_module.load_reusable_chunks_by_file(expected_source_manifest)

        print("\n正在加载 PDF 文档...")
        load_start = time.perf_counter()
        self.data_module.load_documents(cached_chunks=cached_chunks_by_file)
        logger.info("Document loading/chunk preparation completed in %.2fs", time.perf_counter() - load_start)

        print("正在进行 Docling Hybrid chunk...")
        chunks = self.data_module.chunk_documents()

        if not build_index:
            self._print_statistics()
            print("已完成文档解析和 chunk，未构建 Qdrant 索引。")
            return

        expected_manifest = self.index_module.build_expected_manifest(
            document_records=self.data_module.document_records,
            chunks=chunks,
            parser_name=self.config.parser_name,
            parser_mode=self.config.parser_mode,
            parser_options=self.data_module.parser_options,
            chunk_strategy=self.config.chunk_strategy,
            chunk_tokenizer_model=self.config.chunk_tokenizer_model,
            chunk_max_tokens=self.config.chunk_max_tokens,
            chunk_quality_config=self._chunk_quality_manifest_config(),
            build_scope=self.data_module.build_scope,
            selected_files=self.data_module.selected_files,
            total_candidate_files=self.data_module.total_candidate_files,
        )

        print("正在检查 Qdrant 索引 manifest...")
        index_start = time.perf_counter()
        vectorstore, index_action = self.index_module.build_or_update_vector_index(chunks, expected_manifest)
        logger.info("Index build/update completed in %.2fs", time.perf_counter() - index_start)
        if index_action == "rebuilt":
            print("现有索引不可增量复用，已重建 Qdrant 索引。")
        elif index_action == "incremental_updated":
            print("已增量更新 Qdrant 索引。")
        else:
            print("Qdrant 索引内容无变化，已复用现有索引。")

        self.retrieval_module = self._create_retrieval_module(vectorstore, chunks)
        self._print_statistics()
        print("知识库构建完成。")

    def ask_question(
        self,
        question: str,
        stream: bool = False,
        top_k: Optional[int] = None,
        show_context: bool = False,
    ):
        if not all([self.retrieval_module, self.generation_module]):
            raise ValueError("请先构建知识库并初始化生成模块。")

        if top_k is None:
            top_k = (
                self.config.retrieval_final_k
                if self.config.retrieval_mode == "enhanced"
                else self.config.answer_top_k
            )
        if self.config.retrieval_mode == "dense_only":
            relevant_chunks = self.retrieval_module.dense_search(question, top_k=top_k)
        elif self.config.retrieval_mode == "basic":
            relevant_chunks = self.retrieval_module.hybrid_search(question, top_k=top_k)
        else:
            relevant_chunks = self.retrieval_module.enhanced_search(question, top_k=top_k)

        if not relevant_chunks:
            return "抱歉，没有在知识库中找到相关信息。"

        relevant_docs = self.data_module.get_parent_documents(relevant_chunks)
        if show_context:
            print("\n--- 检索上下文（调试）---")
            print(self.generation_module.build_context(relevant_docs, question=question))
            self._print_context_assembly_debug()
            print("\n--- 检索来源（调试）---")
            print(self.generation_module.format_sources(relevant_docs, question=question))
            print("")

        if stream:
            return self.generation_module.generate_answer_stream(question, relevant_docs)
        return self.generation_module.generate_answer(question, relevant_docs)

    def search_by_category(self, category: str, query: str = "") -> List[str]:
        if not self.retrieval_module:
            raise ValueError("请先构建知识库。")
        search_query = query if query else category
        docs = self.retrieval_module.metadata_filtered_search(
            search_query,
            {"category": category},
            top_k=10,
        )
        names = []
        for doc in docs:
            name = doc.metadata.get("file_name") or doc.metadata.get("source") or "unknown"
            if name not in names:
                names.append(name)
        return names

    def get_ingredients_list(self, dish_name: str) -> str:
        if not all([self.retrieval_module, self.generation_module]):
            raise ValueError("请先构建知识库并初始化生成模块。")
        docs = self.retrieval_module.hybrid_search(dish_name, top_k=3)
        return self.generation_module.generate_answer(f"{dish_name} 相关信息是什么？", docs)

    def run_interactive(self):
        self.initialize_system(include_generation=True)
        self.build_knowledge_base()

        print("\n进入交互式问答，输入 quit 或 exit 退出。")
        while True:
            try:
                user_input = input("\n问题: ").strip()
                if user_input.lower() in ["quit", "exit", ""]:
                    break

                stream_choice = input("是否流式输出? (y/n, 默认 y): ").strip().lower()
                use_stream = stream_choice != "n"
                print("\n生成输出:")
                if use_stream:
                    for chunk in self.ask_question(user_input, stream=True, top_k=self.config.answer_top_k):
                        print(chunk, end="", flush=True)
                    print("\n")
                else:
                    print(f"{self.ask_question(user_input, stream=False, top_k=self.config.answer_top_k)}\n")
            except KeyboardInterrupt:
                break
            except Exception as exc:
                print(f"处理问题时出错: {exc}")

    def _extract_filters_from_query(self, query: str) -> dict:
        filters = {}
        for category in DataPreparationModule.get_supported_categories():
            if category in query:
                filters["category"] = category
                break
        for difficulty in sorted(DataPreparationModule.get_supported_difficulties(), key=len, reverse=True):
            if difficulty in query:
                filters["difficulty"] = difficulty
                break
        return filters

    def _print_statistics(self):
        stats = self.data_module.get_statistics()
        print("\n知识库统计:")
        print(f"   PDF 文件数: {stats['total_files']}")
        print(f"   候选 PDF 文件数: {stats['total_candidate_files']}")
        print(f"   构建范围: {stats['build_scope']}")
        print(f"   Parser mode: {stats['parser_mode']}")
        print(f"   Docling 解析缓存命中: {stats['docling_cache_hits']}")
        print(f"   Docling 解析缓存未命中: {stats['docling_cache_misses']}")
        if stats["selected_files"]:
            print(f"   已选择文件数: {len(stats['selected_files'])}")
        print(f"   Docling 文档数: {stats['total_documents']}")
        print(f"   总页数: {stats['total_pages']}")
        print(f"   Chunk 数: {stats['total_chunks']}")
        print(f"   平均 chunk 字符数: {stats['avg_chunk_size']:.1f}")
        print(f"   过短 chunk 数: {stats['short_chunks']}")
        print(f"   过长 chunk 数: {stats['long_chunks']}")
        print(f"   Chunk size buckets: {stats['chunk_size_buckets']}")
        print(f"   Chunk quality counts: {stats['chunk_quality_counts']}")
        print(f"   质量治理前 chunk 数: {stats['chunk_quality_raw_chunk_count']}")
        print(f"   质量治理后 chunk 数: {stats['chunk_quality_final_chunk_count']}")
        print(f"   噪声 chunk 丢弃数: {stats['chunk_quality_boilerplate_dropped']}")
        print(f"   Tiny chunk 原始数: {stats['chunk_quality_tiny_chunks_seen']}")
        print(f"   Tiny chunk 丢弃数: {stats['chunk_quality_tiny_chunks_dropped']}")
        print(f"   Tiny chunk 并入 metadata 数: {stats['chunk_quality_tiny_chunks_attached_to_metadata']}")
        print(f"   Tiny chunk 并入正文数: {stats['chunk_quality_tiny_chunks_merged_into_content']}")
        print(f"   质量治理后独立 tiny chunk 数: {stats['chunk_quality_standalone_tiny_chunks']}")
        print(f"   短 chunk 合并数: {stats['chunk_quality_short_chunks_merged']}")
        print(f"   标题 chunk 并入 headings 数: {stats['chunk_quality_title_chunks_merged']}")
        print(f"   长 chunk 二次切分数: {stats['chunk_quality_long_chunks_split']}")
        print(f"   二次切分子 chunk 数: {stats['chunk_quality_split_child_chunks']}")
        print(f"   可抽取字符数: {stats['total_characters']}")
        print(f"   文档类型分布: {stats['doc_types']}")
        print(f"   每类文档 chunk 数: {stats['chunks_by_doc_type']}")
        print(f"   解析失败文档数: {stats['failed_documents']}")
        print(f"   Parser warning 数: {stats['warning_count']}")

    def _create_retrieval_module(self, vectorstore, chunks: List):
        return RetrievalOptimizationModule(
            vectorstore,
            chunks,
            dense_k=self.config.retrieval_dense_k,
            bm25_k=self.config.retrieval_bm25_k,
            retrieval_candidate_k=self.config.retrieval_candidate_k,
            query_expansion_enabled=self.config.query_expansion_enabled,
            noise_filter_enabled=self.config.noise_filter_enabled,
            metadata_boost_enabled=self.config.metadata_boost_enabled,
            rerank_enabled=self.config.rerank_enabled,
            rerank_config=RerankConfig(
                provider=self.config.rerank_provider,
                model=self.config.rerank_model,
                base_url=self.config.rerank_base_url,
                api_key_file=self.config.rerank_api_key_file,
                timeout_seconds=self.config.rerank_timeout_seconds,
                max_retries=self.config.rerank_max_retries,
                retry_backoff_seconds=self.config.rerank_retry_backoff_seconds,
                document_max_chars=self.config.rerank_document_max_chars,
                fail_open=self.config.rerank_fail_open,
            ),
        )

    def _create_chunk_quality_config(self) -> ChunkQualityConfig:
        return ChunkQualityConfig(
            enabled=self.config.chunk_quality_enabled,
            tiny_chars=self.config.chunk_tiny_chars,
            short_chars=self.config.chunk_short_chars,
            long_chars=self.config.chunk_long_chars,
            split_target_chars=self.config.chunk_split_target_chars,
            split_overlap_chars=self.config.chunk_split_overlap_chars,
            tiny_standalone_enabled=self.config.chunk_tiny_standalone_enabled,
            tiny_keep_if_financial=self.config.chunk_tiny_keep_if_financial,
            tiny_attach_to_neighbor=self.config.chunk_tiny_attach_to_neighbor,
        )

    def _chunk_quality_manifest_config(self) -> dict:
        return {
            "enabled": self.config.chunk_quality_enabled,
            "tiny_chars": self.config.chunk_tiny_chars,
            "short_chars": self.config.chunk_short_chars,
            "long_chars": self.config.chunk_long_chars,
            "split_target_chars": self.config.chunk_split_target_chars,
            "split_overlap_chars": self.config.chunk_split_overlap_chars,
            "tiny_standalone_enabled": self.config.chunk_tiny_standalone_enabled,
            "tiny_keep_if_financial": self.config.chunk_tiny_keep_if_financial,
            "tiny_attach_to_neighbor": self.config.chunk_tiny_attach_to_neighbor,
        }

    def _create_context_assembly_config(self) -> ContextAssemblyConfig:
        return ContextAssemblyConfig(
            enabled=self.config.context_assembly_enabled,
            dedup_enabled=self.config.context_dedup_enabled,
            near_dedup_enabled=self.config.context_near_dedup_enabled,
            near_duplicate_threshold=self.config.context_near_duplicate_threshold,
            noise_filter_enabled=self.config.context_noise_filter_enabled,
            adjacent_merge_enabled=self.config.context_adjacent_merge_enabled,
            adjacent_merge_max_docs=self.config.context_adjacent_merge_max_docs,
            compression_enabled=self.config.context_compression_enabled,
            max_chars=self.config.context_max_chars,
            top_n=self.config.context_top_n,
            per_chunk_max_chars=self.config.context_per_chunk_max_chars,
            min_chunk_chars_for_compression=self.config.context_min_chunk_chars_for_compression,
            sentence_top_n=self.config.context_sentence_top_n,
            keep_table_header=self.config.context_keep_table_header,
        )

    def _print_context_assembly_debug(self):
        debug = self.generation_module.last_context_debug if self.generation_module else {}
        if not debug:
            return
        print("\n--- 上下文组装（调试）---")
        print(f"原始片段数: {debug.get('original_doc_count')}")
        print(f"最终片段数: {debug.get('final_doc_count')}")
        print(f"原始字符数: {debug.get('original_chars')}")
        print(f"最终字符数: {debug.get('final_chars')}")
        print(f"字符压缩比例: {debug.get('char_reduction_ratio')}")
        print(f"精确去重丢弃: {debug.get('exact_dedup_dropped')}")
        print(f"近似去重丢弃: {debug.get('near_dedup_dropped')}")
        print(f"噪声过滤丢弃: {debug.get('noise_filter_dropped')}")
        print(f"相邻合并数量: {debug.get('adjacent_merged')}")
        print(f"压缩片段数: {debug.get('compressed_docs')}")
        print(f"是否截断: {debug.get('truncated')}")


def main():
    parser = argparse.ArgumentParser(description="Run the local RAG system.")
    parser.add_argument("--build-index", action="store_true", help="Only build/reuse chunks and Qdrant index.")
    parser.add_argument("--no-index", action="store_true", help="Parse and chunk documents without Qdrant indexing.")
    parser.add_argument("--ask", default=None, help="Ask one financial RAG question and exit.")
    parser.add_argument("--top-k", type=int, default=None, help="Number of retrieved chunks used for answering.")
    parser.add_argument("--show-context", action="store_true", help="Print retrieved context before the answer.")
    parser.add_argument("--retrieval-mode", choices=["basic", "enhanced"], default=None, help="Retrieval mode for --ask.")
    parser.add_argument("--no-rerank", action="store_true", help="Disable rerank for enhanced retrieval.")
    parser.add_argument("--llm-provider", choices=["moonshot", "deepseek"], default=None, help="LLM provider for answer generation.")
    parser.add_argument("--llm-model", default=None, help="LLM model name. Defaults to provider-specific config.")
    parser.add_argument("--llm-base-url", default=None, help="OpenAI-compatible LLM API base URL.")
    parser.add_argument("--llm-api-key-file", default=None, help="Local ignored API key file for the selected LLM provider.")
    parser.add_argument("--llm-thinking", action=argparse.BooleanOptionalAction, default=None, help="Enable or disable provider thinking mode when supported.")
    parser.add_argument("--no-stream", action="store_true", help="Disable streaming output for --ask.")
    parser.add_argument("--limit", type=int, default=None, help="Limit the number of PDF files to process.")
    parser.add_argument("--offset", type=int, default=0, help="Skip this many matched PDF files before processing.")
    parser.add_argument("--file", dest="file_filter", default=None, help="Process one matching PDF path or file name.")
    parser.add_argument(
        "--parser-mode",
        choices=["docling_no_ocr", "docling_ocr"],
        default=None,
        help="Docling parser mode. Defaults to config parser_mode.",
    )
    args = parser.parse_args()
    config = build_runtime_config(args)

    try:
        if args.build_index or args.no_index:
            rag_system = RecipeRAGSystem(
                config=config,
                require_api_key=False,
                limit=args.limit,
                offset=args.offset,
                file_filter=args.file_filter,
                parser_mode=args.parser_mode,
                retrieval_mode=args.retrieval_mode,
                rerank_enabled=False if args.no_rerank else None,
            )
            rag_system.initialize_system(include_generation=False, include_index=not args.no_index)
            rag_system.build_knowledge_base(build_index=not args.no_index)
            return

        if args.ask:
            rag_system = RecipeRAGSystem(
                config=config,
                require_api_key=True,
                limit=args.limit,
                offset=args.offset,
                file_filter=args.file_filter,
                parser_mode=args.parser_mode,
                retrieval_mode=args.retrieval_mode,
                rerank_enabled=False if args.no_rerank else None,
            )
            rag_system.initialize_system(include_generation=True, include_index=True)
            rag_system.build_knowledge_base(build_index=True)
            use_stream = not args.no_stream
            response = rag_system.ask_question(
                args.ask,
                stream=use_stream,
                top_k=args.top_k,
                show_context=args.show_context,
            )
            print("\n生成输出:")
            if use_stream:
                for chunk in response:
                    print(chunk, end="", flush=True)
                print("")
            else:
                print(response)
            return

        rag_system = RecipeRAGSystem(
            config=config,
            require_api_key=True,
            limit=args.limit,
            offset=args.offset,
            file_filter=args.file_filter,
            parser_mode=args.parser_mode,
        )
        rag_system.run_interactive()
    except Exception as exc:
        logger.error("系统运行出错: %s", exc)
        print(f"系统错误: {exc}")


def build_runtime_config(args: argparse.Namespace) -> RAGConfig:
    config = DEFAULT_CONFIG
    updates = {}
    if args.llm_provider:
        updates["llm_provider"] = args.llm_provider
        if args.llm_provider == "deepseek" and args.llm_model is None:
            updates["llm_model"] = "deepseek-v4-flash"
        if args.llm_provider == "deepseek" and args.llm_base_url is None:
            updates["llm_base_url"] = "https://api.deepseek.com"
        if args.llm_provider == "deepseek" and args.llm_api_key_file is None:
            updates["llm_api_key_file"] = str(DEEPSEEK_API_KEY_FILE)
    if args.llm_model:
        updates["llm_model"] = args.llm_model
    if args.llm_base_url:
        updates["llm_base_url"] = args.llm_base_url
    if args.llm_api_key_file:
        updates["llm_api_key_file"] = args.llm_api_key_file
    if args.llm_thinking is not None:
        updates["llm_thinking_enabled"] = args.llm_thinking
    return replace(config, **updates) if updates else config


if __name__ == "__main__":
    main()
