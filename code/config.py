"""
RAG系统配置文件
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = Path(__file__).resolve().parent

@dataclass
class RAGConfig:
    """RAG系统配置类"""

    # 路径配置
    data_path: str = str(PROJECT_ROOT / "data")
    index_save_path: str = str(CODE_ROOT / "vector_index_pdf")
    index_manifest_path: str = str(CODE_ROOT / "index_manifests" / "finance_docs_manifest.json")
    chunk_cache_path: str = str(CODE_ROOT / "index_manifests" / "finance_docs_chunks.jsonl")
    qdrant_path: str = str(CODE_ROOT / "qdrant_storage")
    qdrant_collection_name: str = "finance_docs"
    qdrant_batch_size: int = 32

    # 模型配置
    parser_name: str = "docling"
    parser_mode: str = "docling_no_ocr"
    docling_do_table_structure: bool = True
    docling_batch_size: int = 1
    docling_queue_max_size: int = 8
    docling_cache_enabled: bool = True
    docling_cache_path: str = str(CODE_ROOT / "docling_cache")
    chunk_strategy: str = "docling_hybrid_quality_v4"
    chunk_tokenizer_model: str = "BAAI/bge-m3"
    chunk_max_tokens: int = 1024
    chunk_quality_enabled: bool = True
    chunk_tiny_chars: int = 40
    chunk_short_chars: int = 100
    chunk_long_chars: int = 2500
    chunk_split_target_chars: int = 1000
    chunk_split_overlap_chars: int = 150
    chunk_tiny_standalone_enabled: bool = False
    chunk_tiny_keep_if_financial: bool = False
    chunk_tiny_attach_to_neighbor: bool = True
    embedding_provider: str = "siliconflow"
    embedding_model: str = "BAAI/bge-m3"
    embedding_dimension: int = 1024
    embedding_device: str = "cpu"
    embedding_base_url: str = "https://api.siliconflow.cn/v1"
    embedding_api_key_file: str = str(CODE_ROOT / "siliconflow_api_key.txt")
    embedding_timeout_seconds: int = 120
    embedding_max_retries: int = 3
    embedding_retry_backoff_seconds: float = 2.0
    llm_provider: str = "moonshot"
    llm_model: str = "kimi-k2.5"
    llm_base_url: str = "https://api.moonshot.cn/v1"
    llm_api_key_file: str = str(CODE_ROOT / "api_key.txt")
    llm_timeout_seconds: int = 120
    llm_max_retries: int = 3
    llm_thinking_enabled: bool = False

    # 检索配置
    answer_top_k: int = 5
    retrieval_dense_k: int = 8
    retrieval_bm25_k: int = 8
    retrieval_mode: str = "enhanced"
    query_expansion_enabled: bool = True
    noise_filter_enabled: bool = True
    metadata_boost_enabled: bool = True
    retrieval_candidate_k: int = 30
    retrieval_final_k: int = 8
    rerank_enabled: bool = True
    rerank_provider: str = "siliconflow"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_base_url: str = "https://api.siliconflow.cn/v1"
    rerank_api_key_file: str = str(CODE_ROOT / "siliconflow_api_key.txt")
    rerank_timeout_seconds: int = 120
    rerank_max_retries: int = 3
    rerank_retry_backoff_seconds: float = 2.0
    rerank_document_max_chars: int = 2000
    rerank_fail_open: bool = True

    # 生成配置
    max_tokens: int = 2048
    context_max_chars: int = 8000
    context_assembly_enabled: bool = True
    context_dedup_enabled: bool = True
    context_near_dedup_enabled: bool = True
    context_near_duplicate_threshold: float = 0.85
    context_noise_filter_enabled: bool = True
    context_adjacent_merge_enabled: bool = True
    context_adjacent_merge_max_docs: int = 2
    context_compression_enabled: bool = True
    context_top_n: int = 4
    context_per_chunk_max_chars: int = 1200
    context_min_chunk_chars_for_compression: int = 600
    context_sentence_top_n: int = 6
    context_keep_table_header: bool = True

    def __post_init__(self):
        """初始化后的处理"""
        pass
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'RAGConfig':
        """从字典创建配置对象"""
        return cls(**config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'data_path': self.data_path,
            'index_save_path': self.index_save_path,
            'index_manifest_path': self.index_manifest_path,
            'chunk_cache_path': self.chunk_cache_path,
            'qdrant_path': self.qdrant_path,
            'qdrant_collection_name': self.qdrant_collection_name,
            'qdrant_batch_size': self.qdrant_batch_size,
            'parser_name': self.parser_name,
            'parser_mode': self.parser_mode,
            'docling_do_table_structure': self.docling_do_table_structure,
            'docling_batch_size': self.docling_batch_size,
            'docling_queue_max_size': self.docling_queue_max_size,
            'docling_cache_enabled': self.docling_cache_enabled,
            'docling_cache_path': self.docling_cache_path,
            'chunk_strategy': self.chunk_strategy,
            'chunk_tokenizer_model': self.chunk_tokenizer_model,
            'chunk_max_tokens': self.chunk_max_tokens,
            'chunk_quality_enabled': self.chunk_quality_enabled,
            'chunk_tiny_chars': self.chunk_tiny_chars,
            'chunk_short_chars': self.chunk_short_chars,
            'chunk_long_chars': self.chunk_long_chars,
            'chunk_split_target_chars': self.chunk_split_target_chars,
            'chunk_split_overlap_chars': self.chunk_split_overlap_chars,
            'chunk_tiny_standalone_enabled': self.chunk_tiny_standalone_enabled,
            'chunk_tiny_keep_if_financial': self.chunk_tiny_keep_if_financial,
            'chunk_tiny_attach_to_neighbor': self.chunk_tiny_attach_to_neighbor,
            'embedding_provider': self.embedding_provider,
            'embedding_model': self.embedding_model,
            'embedding_dimension': self.embedding_dimension,
            'embedding_device': self.embedding_device,
            'embedding_base_url': self.embedding_base_url,
            'embedding_api_key_file': self.embedding_api_key_file,
            'embedding_timeout_seconds': self.embedding_timeout_seconds,
            'embedding_max_retries': self.embedding_max_retries,
            'embedding_retry_backoff_seconds': self.embedding_retry_backoff_seconds,
            'llm_provider': self.llm_provider,
            'llm_model': self.llm_model,
            'llm_base_url': self.llm_base_url,
            'llm_api_key_file': self.llm_api_key_file,
            'llm_timeout_seconds': self.llm_timeout_seconds,
            'llm_max_retries': self.llm_max_retries,
            'llm_thinking_enabled': self.llm_thinking_enabled,
            'answer_top_k': self.answer_top_k,
            'retrieval_dense_k': self.retrieval_dense_k,
            'retrieval_bm25_k': self.retrieval_bm25_k,
            'retrieval_mode': self.retrieval_mode,
            'query_expansion_enabled': self.query_expansion_enabled,
            'noise_filter_enabled': self.noise_filter_enabled,
            'metadata_boost_enabled': self.metadata_boost_enabled,
            'retrieval_candidate_k': self.retrieval_candidate_k,
            'retrieval_final_k': self.retrieval_final_k,
            'rerank_enabled': self.rerank_enabled,
            'rerank_provider': self.rerank_provider,
            'rerank_model': self.rerank_model,
            'rerank_base_url': self.rerank_base_url,
            'rerank_api_key_file': self.rerank_api_key_file,
            'rerank_timeout_seconds': self.rerank_timeout_seconds,
            'rerank_max_retries': self.rerank_max_retries,
            'rerank_retry_backoff_seconds': self.rerank_retry_backoff_seconds,
            'rerank_document_max_chars': self.rerank_document_max_chars,
            'rerank_fail_open': self.rerank_fail_open,
            'max_tokens': self.max_tokens,
            'context_max_chars': self.context_max_chars,
            'context_assembly_enabled': self.context_assembly_enabled,
            'context_dedup_enabled': self.context_dedup_enabled,
            'context_near_dedup_enabled': self.context_near_dedup_enabled,
            'context_near_duplicate_threshold': self.context_near_duplicate_threshold,
            'context_noise_filter_enabled': self.context_noise_filter_enabled,
            'context_adjacent_merge_enabled': self.context_adjacent_merge_enabled,
            'context_adjacent_merge_max_docs': self.context_adjacent_merge_max_docs,
            'context_compression_enabled': self.context_compression_enabled,
            'context_top_n': self.context_top_n,
            'context_per_chunk_max_chars': self.context_per_chunk_max_chars,
            'context_min_chunk_chars_for_compression': self.context_min_chunk_chars_for_compression,
            'context_sentence_top_n': self.context_sentence_top_n,
            'context_keep_table_header': self.context_keep_table_header
        }

# 默认配置实例
DEFAULT_CONFIG = RAGConfig()
