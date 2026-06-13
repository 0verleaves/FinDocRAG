import json
import logging
import shutil
import time
from hashlib import sha256
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models

from .embeddings import create_embeddings


logger = logging.getLogger(__name__)


class IndexConstructionModule:
    """Build and reuse a local Qdrant dense vector index."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        qdrant_path: str = "./qdrant_storage",
        collection_name: str = "finance_docs",
        manifest_path: str = "./index_manifests/finance_docs_manifest.json",
        chunk_cache_path: str = "./index_manifests/finance_docs_chunks.jsonl",
        embedding_provider: str = "siliconflow",
        embedding_dimension: int = 1024,
        embedding_device: str = "cpu",
        embedding_base_url: str = "https://api.siliconflow.cn/v1",
        embedding_api_key_file: str = "./siliconflow_api_key.txt",
        embedding_timeout_seconds: int = 120,
        embedding_max_retries: int = 3,
        embedding_retry_backoff_seconds: float = 2.0,
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.qdrant_path = str(Path(qdrant_path).resolve())
        self.collection_name = collection_name
        self.manifest_path = Path(manifest_path).resolve()
        self.chunk_cache_path = Path(chunk_cache_path).resolve()
        self.embedding_provider = embedding_provider
        self.embedding_dimension = embedding_dimension
        self.embedding_device = embedding_device
        self.embedding_base_url = embedding_base_url
        self.embedding_api_key_file = str(Path(embedding_api_key_file).resolve())
        self.embedding_timeout_seconds = embedding_timeout_seconds
        self.embedding_max_retries = embedding_max_retries
        self.embedding_retry_backoff_seconds = embedding_retry_backoff_seconds
        self.batch_size = batch_size
        self.embeddings = None
        self.vectorstore: Optional[QdrantVectorStore] = None
        self.client: Optional[QdrantClient] = None
        self._last_manifest: Optional[Dict[str, Any]] = None

    def setup_embeddings(self):
        logger.info(
            "Initializing embedding provider=%s model=%s base_url=%s",
            self.embedding_provider,
            self.model_name,
            self.embedding_base_url if self.embedding_provider == "siliconflow" else "local",
        )
        self.embeddings = create_embeddings(
            provider=self.embedding_provider,
            model_name=self.model_name,
            embedding_dimension=self.embedding_dimension,
            embedding_device=self.embedding_device,
            base_url=self.embedding_base_url,
            api_key_file=self.embedding_api_key_file,
            timeout_seconds=self.embedding_timeout_seconds,
            max_retries=self.embedding_max_retries,
            retry_backoff_seconds=self.embedding_retry_backoff_seconds,
        )

    def build_expected_manifest(
        self,
        document_records: List[Dict[str, Any]],
        chunks: List[Document],
        parser_name: str,
        parser_mode: str,
        parser_options: Dict[str, Any],
        chunk_strategy: str,
        chunk_tokenizer_model: str,
        chunk_max_tokens: int,
        chunk_quality_config: Optional[Dict[str, Any]] = None,
        build_scope: str = "full",
        selected_files: Optional[List[str]] = None,
        total_candidate_files: Optional[int] = None,
    ) -> Dict[str, Any]:
        file_hashes = {
            record["relative_path"]: record["file_hash"]
            for record in sorted(document_records, key=lambda item: item["relative_path"])
        }
        return {
            "parser_name": parser_name,
            "parser_mode": parser_mode,
            "parser_options": parser_options,
            "chunk_strategy": chunk_strategy,
            "chunk_tokenizer_model": chunk_tokenizer_model,
            "chunk_max_tokens": chunk_max_tokens,
            "chunk_quality_config": chunk_quality_config or {},
            "embedding_provider": self.embedding_provider,
            "embedding_base_url": self._manifest_embedding_base_url(),
            "embedding_model": self.model_name,
            "embedding_dimension": self.embedding_dimension,
            "embedding_device": self._manifest_embedding_device(),
            "vector_db": "qdrant_local",
            "qdrant_path": self.qdrant_path,
            "qdrant_collection_name": self.collection_name,
            "distance": "Cosine",
            "file_hashes": file_hashes,
            "document_count": len(document_records),
            "chunk_count": len(chunks),
            "documents": self._manifest_documents(chunks),
            "build_scope": build_scope,
            "selected_files": selected_files or [],
            "processed_files": sorted(file_hashes.keys()),
            "total_candidate_files": total_candidate_files,
            "batch_size": self.batch_size,
            "chunk_cache_path": str(self.chunk_cache_path),
        }

    def build_expected_source_manifest(
        self,
        source_signature: Dict[str, Any],
        parser_name: str,
        parser_mode: str,
        parser_options: Dict[str, Any],
        chunk_strategy: str,
        chunk_tokenizer_model: str,
        chunk_max_tokens: int,
        chunk_quality_config: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        return {
            "parser_name": parser_name,
            "parser_mode": parser_mode,
            "parser_options": parser_options,
            "chunk_strategy": chunk_strategy,
            "chunk_tokenizer_model": chunk_tokenizer_model,
            "chunk_max_tokens": chunk_max_tokens,
            "chunk_quality_config": chunk_quality_config or {},
            "embedding_provider": self.embedding_provider,
            "embedding_base_url": self._manifest_embedding_base_url(),
            "embedding_model": self.model_name,
            "embedding_dimension": self.embedding_dimension,
            "embedding_device": self._manifest_embedding_device(),
            "vector_db": "qdrant_local",
            "qdrant_path": self.qdrant_path,
            "qdrant_collection_name": self.collection_name,
            "distance": "Cosine",
            "file_hashes": source_signature.get("file_hashes", {}),
            "build_scope": source_signature.get("build_scope", "unknown"),
            "selected_files": source_signature.get("selected_files", []),
            "processed_files": source_signature.get("processed_files", []),
            "total_candidate_files": source_signature.get("total_candidate_files"),
            "document_count": source_signature.get("document_count"),
            "chunk_cache_path": str(self.chunk_cache_path),
        }

    def load_reusable_index(self, expected_source_manifest: Dict[str, Any]):
        if not self.can_reuse_index(expected_source_manifest):
            return None
        return self.load_index()

    def can_reuse_index(self, expected_source_manifest: Dict[str, Any]) -> bool:
        current_manifest = self._read_manifest()
        if current_manifest is None:
            logger.info("Index manifest is missing.")
            return False

        for key, expected_value in expected_source_manifest.items():
            if current_manifest.get(key) != expected_value:
                logger.info("Index manifest source/config mismatch at key: %s", key)
                return False

        if not self._collection_exists():
            logger.info("Qdrant collection does not exist: %s", self.collection_name)
            return False

        point_count = self._point_count()
        if point_count != current_manifest.get("chunk_count"):
            logger.info(
                "Qdrant point count mismatch: actual=%s expected=%s",
                point_count,
                current_manifest.get("chunk_count"),
            )
            return False

        if not self.chunk_cache_path.exists():
            logger.info("Chunk cache is missing: %s", self.chunk_cache_path)
            return False

        cache_hash = self._file_hash(self.chunk_cache_path)
        if cache_hash != current_manifest.get("chunk_cache_hash"):
            logger.info("Chunk cache hash mismatch.")
            return False

        return True

    def load_chunk_cache(self) -> List[Document]:
        chunks: List[Document] = []
        with self.chunk_cache_path.open("r", encoding="utf-8") as cache_file:
            for line in cache_file:
                if not line.strip():
                    continue
                item = json.loads(line)
                chunks.append(Document(
                    page_content=item["page_content"],
                    metadata=item.get("metadata") or {},
                ))
        logger.info("Loaded %s chunks from cache: %s", len(chunks), self.chunk_cache_path)
        return chunks

    def load_reusable_chunks_by_file(self, expected_source_manifest: Dict[str, Any]) -> Dict[str, List[Document]]:
        current_manifest = self._read_manifest()
        if current_manifest is None or not self.chunk_cache_path.exists():
            return {}

        chunk_keys = [
            "parser_name",
            "parser_mode",
            "parser_options",
            "chunk_strategy",
            "chunk_tokenizer_model",
            "chunk_max_tokens",
            "chunk_quality_config",
        ]
        for key in chunk_keys:
            if current_manifest.get(key) != expected_source_manifest.get(key):
                logger.info("Chunk cache cannot be reused, mismatch at key: %s", key)
                return {}

        cache_hash = current_manifest.get("chunk_cache_hash")
        if not cache_hash or self._file_hash(self.chunk_cache_path) != cache_hash:
            logger.info("Chunk cache cannot be reused because the cache hash is stale.")
            return {}

        return self._chunks_by_relative_path(self.load_chunk_cache())

    def load_index(self, expected_manifest: Optional[Dict[str, Any]] = None):
        if expected_manifest is not None and not self._is_index_current(expected_manifest):
            return None

        if not self._collection_exists():
            logger.info("Qdrant collection does not exist: %s", self.collection_name)
            return None

        if not self.embeddings:
            self.setup_embeddings()
        self.vectorstore = QdrantVectorStore(
            client=self._get_client(),
            collection_name=self.collection_name,
            embedding=self.embeddings,
            distance=models.Distance.COSINE,
            validate_embeddings=False,
            validate_collection_config=False,
        )
        logger.info("Loaded Qdrant collection: %s", self.collection_name)
        return self.vectorstore

    def build_or_update_vector_index(self, chunks: List[Document], manifest: Dict[str, Any]):
        if not self._can_incrementally_update(manifest):
            return self.build_vector_index(chunks, manifest), "rebuilt"

        current_manifest = self._read_manifest() or {}
        current_chunks = self.load_chunk_cache()
        current_docs = self._documents_by_relative_path(
            current_manifest.get("documents") or self._manifest_documents(current_chunks)
        )
        target_docs = self._documents_by_relative_path(manifest.get("documents") or [])

        removed_or_changed_docs = [
            current_doc
            for relative_path, current_doc in current_docs.items()
            if (
                relative_path not in target_docs
                or current_doc.get("file_hash") != target_docs[relative_path].get("file_hash")
            )
        ]
        new_or_changed_paths = {
            relative_path
            for relative_path, target_doc in target_docs.items()
            if (
                relative_path not in current_docs
                or current_docs[relative_path].get("file_hash") != target_doc.get("file_hash")
            )
        }
        chunks_to_add = [
            chunk
            for chunk in chunks
            if chunk.metadata.get("relative_path") in new_or_changed_paths
        ]

        if not self.embeddings:
            self.setup_embeddings()
        self.vectorstore = QdrantVectorStore(
            client=self._get_client(),
            collection_name=self.collection_name,
            embedding=self.embeddings,
            distance=models.Distance.COSINE,
            validate_embeddings=False,
            validate_collection_config=False,
        )

        deleted_points = 0
        for doc in removed_or_changed_docs:
            deleted_points += self._delete_doc_points(doc)
        if deleted_points:
            logger.info("Deleted %s stale Qdrant points.", deleted_points)

        if chunks_to_add:
            self._add_chunk_batches(chunks_to_add)
        else:
            logger.info("No new or changed chunks need embedding.")

        manifest_with_cache = deepcopy(manifest)
        manifest_with_cache["chunk_cache_hash"] = self._write_chunk_cache(chunks)
        self._save_manifest(manifest_with_cache)

        point_count = self._point_count()
        if point_count != len(chunks):
            logger.warning(
                "Incremental index point count mismatch after update: actual=%s expected=%s",
                point_count,
                len(chunks),
            )
        else:
            logger.info("Incremental Qdrant index update complete.")
        if deleted_points or chunks_to_add:
            return self.vectorstore, "incremental_updated"
        return self.vectorstore, "unchanged"

    def build_vector_index(self, chunks: List[Document], manifest: Dict[str, Any]):
        if not chunks:
            raise ValueError("Document chunks must not be empty.")

        if not self.embeddings:
            self.setup_embeddings()
        self._reset_local_storage()
        client = self._get_client()
        client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=self.embedding_dimension,
                distance=models.Distance.COSINE,
            ),
        )

        logger.info(
            "Building Qdrant collection %s with %s chunks, batch_size=%s",
            self.collection_name,
            len(chunks),
            self.batch_size,
        )
        self.vectorstore = QdrantVectorStore(
            client=client,
            collection_name=self.collection_name,
            embedding=self.embeddings,
            distance=models.Distance.COSINE,
            validate_embeddings=False,
            validate_collection_config=False,
        )

        self._add_chunk_batches(chunks)

        manifest_with_cache = deepcopy(manifest)
        manifest_with_cache["chunk_cache_hash"] = self._write_chunk_cache(chunks)
        self._save_manifest(manifest_with_cache)
        logger.info("Qdrant index build complete.")
        return self.vectorstore

    def add_documents(self, new_chunks: List[Document]):
        if not self.vectorstore:
            raise ValueError("Please build or load the vector index first.")
        self.vectorstore.add_documents(new_chunks)

    def save_index(self):
        if not self.vectorstore:
            raise ValueError("Please build or load the vector index first.")
        if self._last_manifest:
            self._save_manifest(self._last_manifest)
        logger.info("Qdrant local mode persists data at: %s", self.qdrant_path)

    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        if not self.vectorstore:
            raise ValueError("Please build or load the vector index first.")
        return self.vectorstore.similarity_search(query, k=k)

    def _get_client(self) -> QdrantClient:
        if self.client is None:
            Path(self.qdrant_path).mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=self.qdrant_path)
        return self.client

    def _close_client(self) -> None:
        if self.client is None:
            return
        close = getattr(self.client, "close", None)
        if callable(close):
            close()
        self.client = None

    def _reset_local_storage(self) -> None:
        self._close_client()
        storage_path = Path(self.qdrant_path)
        if storage_path.exists():
            shutil.rmtree(storage_path)
        storage_path.mkdir(parents=True, exist_ok=True)

    def _collection_exists(self) -> bool:
        try:
            return self._get_client().collection_exists(self.collection_name)
        except Exception as exc:
            logger.warning("Unable to inspect Qdrant collection: %s", exc)
            return False

    def _point_count(self) -> Optional[int]:
        if not self._collection_exists():
            return None
        try:
            return self._get_client().count(self.collection_name, exact=True).count
        except Exception as exc:
            logger.warning("Unable to count Qdrant points: %s", exc)
            return None

    def _is_index_current(self, expected_manifest: Dict[str, Any]) -> bool:
        current_manifest = self._read_manifest()
        if current_manifest is None:
            logger.info("Index manifest is missing.")
            return False

        comparable_current = self._comparable_manifest(current_manifest)
        comparable_expected = self._comparable_manifest(expected_manifest)
        if comparable_current != comparable_expected:
            logger.info("Index manifest does not match current parser/chunk/embedding/source config.")
            return False

        point_count = self._point_count()
        if point_count != expected_manifest.get("chunk_count"):
            logger.info(
                "Qdrant point count mismatch: actual=%s expected=%s",
                point_count,
                expected_manifest.get("chunk_count"),
            )
            return False

        if not self.chunk_cache_path.exists():
            logger.info("Chunk cache is missing: %s", self.chunk_cache_path)
            return False

        expected_cache_hash = current_manifest.get("chunk_cache_hash")
        if not expected_cache_hash or self._file_hash(self.chunk_cache_path) != expected_cache_hash:
            logger.info("Chunk cache is missing or stale.")
            return False

        return True

    def _read_manifest(self) -> Optional[Dict[str, Any]]:
        if not self.manifest_path.exists():
            return None
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Unable to read index manifest: %s", exc)
            return None

    def _save_manifest(self, manifest: Dict[str, Any]) -> None:
        manifest_to_save = deepcopy(manifest)
        manifest_to_save["built_at"] = datetime.now().isoformat(timespec="seconds")
        manifest_to_save["point_count"] = self._point_count()
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest_path.write_text(
            json.dumps(manifest_to_save, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._last_manifest = manifest
        logger.info("Saved index manifest: %s", self.manifest_path)

    def _write_chunk_cache(self, chunks: List[Document]) -> str:
        self.chunk_cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.chunk_cache_path.open("w", encoding="utf-8") as cache_file:
            for chunk in chunks:
                cache_file.write(json.dumps({
                    "page_content": chunk.page_content,
                    "metadata": chunk.metadata,
                }, ensure_ascii=False) + "\n")
        cache_hash = self._file_hash(self.chunk_cache_path)
        logger.info("Saved chunk cache: %s", self.chunk_cache_path)
        return cache_hash

    def _file_hash(self, path: Path) -> str:
        digest = sha256()
        with path.open("rb") as file_obj:
            for block in iter(lambda: file_obj.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _point_id(self, chunk: Document) -> int:
        chunk_id = chunk.metadata.get("chunk_id")
        if not chunk_id:
            chunk_id = sha256(chunk.page_content.encode("utf-8")).hexdigest()
        return self._point_id_from_chunk_id(str(chunk_id))

    def _point_id_from_chunk_id(self, chunk_id: str) -> int:
        return int(str(chunk_id)[:16], 16)

    def _comparable_manifest(self, manifest: Dict[str, Any]) -> Dict[str, Any]:
        comparable = deepcopy(manifest)
        comparable.pop("built_at", None)
        comparable.pop("point_count", None)
        comparable.pop("chunk_cache_hash", None)
        return comparable

    def _can_incrementally_update(self, expected_manifest: Dict[str, Any]) -> bool:
        current_manifest = self._read_manifest()
        if current_manifest is None:
            logger.info("Cannot incrementally update because index manifest is missing.")
            return False
        if not self._collection_exists():
            logger.info("Cannot incrementally update because collection is missing.")
            return False
        if not self.chunk_cache_path.exists():
            logger.info("Cannot incrementally update because chunk cache is missing.")
            return False

        compatible_keys = [
            "parser_name",
            "parser_mode",
            "parser_options",
            "chunk_strategy",
            "chunk_tokenizer_model",
            "chunk_max_tokens",
            "chunk_quality_config",
            "embedding_provider",
            "embedding_base_url",
            "embedding_model",
            "embedding_dimension",
            "embedding_device",
            "vector_db",
            "qdrant_path",
            "qdrant_collection_name",
            "distance",
            "batch_size",
            "chunk_cache_path",
        ]
        for key in compatible_keys:
            if current_manifest.get(key) != expected_manifest.get(key):
                logger.info("Cannot incrementally update, mismatch at key: %s", key)
                return False

        cache_hash = current_manifest.get("chunk_cache_hash")
        if not cache_hash or self._file_hash(self.chunk_cache_path) != cache_hash:
            logger.info("Cannot incrementally update because chunk cache is stale.")
            return False

        return True

    def _add_chunk_batches(self, chunks: List[Document]) -> None:
        indexed = 0
        batch_number = 1
        total_start = time.perf_counter()
        while indexed < len(chunks):
            batch = chunks[indexed: indexed + self.batch_size]
            batch_start = time.perf_counter()
            self.vectorstore.add_documents(
                batch,
                ids=[self._point_id(chunk) for chunk in batch],
                batch_size=self.batch_size,
            )
            elapsed = time.perf_counter() - batch_start
            indexed += len(batch)
            logger.info(
                "Indexed chunk batch %s: %s/%s in %.2fs",
                batch_number,
                indexed,
                len(chunks),
                elapsed,
            )
            batch_number += 1
        logger.info("Embedded and indexed %s chunks in %.2fs", len(chunks), time.perf_counter() - total_start)

    def _delete_doc_points(self, doc: Dict[str, Any]) -> int:
        chunk_ids = doc.get("chunk_ids") or []
        point_ids = [self._point_id_from_chunk_id(str(chunk_id)) for chunk_id in chunk_ids if chunk_id]
        if not point_ids:
            return 0
        self._get_client().delete(
            collection_name=self.collection_name,
            points_selector=models.PointIdsList(points=point_ids),
        )
        logger.info(
            "Deleted %s points for document: %s",
            len(point_ids),
            doc.get("relative_path") or doc.get("doc_id"),
        )
        return len(point_ids)

    def _manifest_documents(self, chunks: List[Document]) -> List[Dict[str, Any]]:
        by_doc: Dict[str, Dict[str, Any]] = {}
        for chunk in chunks:
            metadata = chunk.metadata
            relative_path = metadata.get("relative_path")
            if not relative_path:
                continue
            item = by_doc.setdefault(
                relative_path,
                {
                    "relative_path": relative_path,
                    "file_hash": metadata.get("file_hash"),
                    "doc_id": metadata.get("doc_id"),
                    "source": metadata.get("source"),
                    "file_name": metadata.get("file_name"),
                    "doc_type": metadata.get("doc_type"),
                    "page_count": metadata.get("page_count"),
                    "char_count": metadata.get("char_count"),
                    "chunk_ids": [],
                    "chunk_count": 0,
                },
            )
            chunk_id = metadata.get("chunk_id")
            if chunk_id:
                item["chunk_ids"].append(chunk_id)
            item["chunk_count"] += 1
        return [by_doc[key] for key in sorted(by_doc)]

    def _documents_by_relative_path(self, documents: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        return {
            document["relative_path"]: document
            for document in documents
            if document.get("relative_path")
        }

    def _chunks_by_relative_path(self, chunks: List[Document]) -> Dict[str, List[Document]]:
        by_file: Dict[str, List[Document]] = {}
        for chunk in chunks:
            relative_path = chunk.metadata.get("relative_path")
            if not relative_path:
                continue
            by_file.setdefault(relative_path, []).append(chunk)
        return by_file

    def _manifest_embedding_base_url(self) -> Optional[str]:
        if self.embedding_provider == "siliconflow":
            return self.embedding_base_url.rstrip("/")
        return None

    def _manifest_embedding_device(self) -> Optional[str]:
        if self.embedding_provider == "local_huggingface":
            return self.embedding_device
        return None
