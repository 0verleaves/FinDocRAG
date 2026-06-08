import json
import logging
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models


logger = logging.getLogger(__name__)


class IndexConstructionModule:
    """Build and reuse a local Qdrant dense vector index."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        qdrant_path: str = "./qdrant_storage",
        collection_name: str = "finance_docs",
        manifest_path: str = "./index_manifests/finance_docs_manifest.json",
        embedding_dimension: int = 1024,
        embedding_device: str = "cpu",
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.qdrant_path = str(Path(qdrant_path).resolve())
        self.collection_name = collection_name
        self.manifest_path = Path(manifest_path).resolve()
        self.embedding_dimension = embedding_dimension
        self.embedding_device = embedding_device
        self.batch_size = batch_size
        self.embeddings = None
        self.vectorstore: Optional[QdrantVectorStore] = None
        self.client: Optional[QdrantClient] = None
        self._last_manifest: Optional[Dict[str, Any]] = None
        self.setup_embeddings()

    def setup_embeddings(self):
        logger.info("Initializing embedding model: %s", self.model_name)
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model_name,
            model_kwargs={"device": self.embedding_device},
            encode_kwargs={"normalize_embeddings": True},
        )

    def build_expected_manifest(
        self,
        document_records: List[Dict[str, Any]],
        chunks: List[Document],
        parser_name: str,
        chunk_strategy: str,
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
            "chunk_strategy": chunk_strategy,
            "embedding_model": self.model_name,
            "embedding_dimension": self.embedding_dimension,
            "embedding_device": self.embedding_device,
            "vector_db": "qdrant_local",
            "qdrant_path": self.qdrant_path,
            "qdrant_collection_name": self.collection_name,
            "distance": "Cosine",
            "file_hashes": file_hashes,
            "document_count": len(document_records),
            "chunk_count": len(chunks),
            "build_scope": build_scope,
            "selected_files": selected_files or [],
            "processed_files": sorted(file_hashes.keys()),
            "total_candidate_files": total_candidate_files,
            "batch_size": self.batch_size,
        }

    def load_index(self, expected_manifest: Optional[Dict[str, Any]] = None):
        if expected_manifest is not None and not self._is_index_current(expected_manifest):
            return None

        if not self._collection_exists():
            logger.info("Qdrant collection does not exist: %s", self.collection_name)
            return None

        self.vectorstore = QdrantVectorStore(
            client=self._get_client(),
            collection_name=self.collection_name,
            embedding=self.embeddings,
            distance=models.Distance.COSINE,
        )
        logger.info("Loaded Qdrant collection: %s", self.collection_name)
        return self.vectorstore

    def build_vector_index(self, chunks: List[Document], manifest: Dict[str, Any]):
        if not chunks:
            raise ValueError("Document chunks must not be empty.")

        Path(self.qdrant_path).mkdir(parents=True, exist_ok=True)
        if self._collection_exists():
            self._get_client().delete_collection(self.collection_name)
        self._close_client()

        logger.info(
            "Building Qdrant collection %s with %s chunks, batch_size=%s",
            self.collection_name,
            len(chunks),
            self.batch_size,
        )
        first_batch = chunks[: self.batch_size]
        self.vectorstore = QdrantVectorStore.from_documents(
            documents=first_batch,
            embedding=self.embeddings,
            path=self.qdrant_path,
            collection_name=self.collection_name,
            distance=models.Distance.COSINE,
            force_recreate=True,
            batch_size=self.batch_size,
        )
        self.client = self.vectorstore.client
        logger.info("Indexed chunk batch 1: %s/%s", len(first_batch), len(chunks))

        indexed = len(first_batch)
        batch_number = 2
        while indexed < len(chunks):
            batch = chunks[indexed: indexed + self.batch_size]
            self.vectorstore.add_documents(batch, batch_size=self.batch_size)
            indexed += len(batch)
            logger.info("Indexed chunk batch %s: %s/%s", batch_number, indexed, len(chunks))
            batch_number += 1

        self._save_manifest(manifest)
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

    def _comparable_manifest(self, manifest: Dict[str, Any]) -> Dict[str, Any]:
        comparable = deepcopy(manifest)
        comparable.pop("built_at", None)
        comparable.pop("point_count", None)
        return comparable
