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
    docling_do_table_structure: bool = False
    docling_batch_size: int = 1
    docling_queue_max_size: int = 8
    chunk_strategy: str = "docling_hybrid_v1"
    chunk_tokenizer_model: str = "BAAI/bge-m3"
    chunk_max_tokens: int = 1024
    embedding_model: str = "BAAI/bge-m3"
    embedding_dimension: int = 1024
    embedding_device: str = "cpu"
    llm_model: str = "kimi-k2.5"

    # 检索配置
    top_k: int = 3

    # 生成配置
    max_tokens: int = 2048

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
            'chunk_strategy': self.chunk_strategy,
            'chunk_tokenizer_model': self.chunk_tokenizer_model,
            'chunk_max_tokens': self.chunk_max_tokens,
            'embedding_model': self.embedding_model,
            'embedding_dimension': self.embedding_dimension,
            'embedding_device': self.embedding_device,
            'llm_model': self.llm_model,
            'top_k': self.top_k,
            'max_tokens': self.max_tokens
        }

# 默认配置实例
DEFAULT_CONFIG = RAGConfig()
