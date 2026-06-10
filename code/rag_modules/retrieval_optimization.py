import logging
from typing import Any, Dict, List

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document


logger = logging.getLogger(__name__)


class RetrievalOptimizationModule:
    """Hybrid retrieval with dense vector search, local BM25, and RRF."""

    def __init__(
        self,
        vectorstore: Any,
        chunks: List[Document],
        dense_k: int = 8,
        bm25_k: int = 8,
    ):
        self.vectorstore = vectorstore
        self.chunks = chunks
        self.dense_k = dense_k
        self.bm25_k = bm25_k
        self.setup_retrievers()

    def setup_retrievers(self):
        logger.info("Setting up dense and BM25 retrievers.")
        self.vector_retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.dense_k},
        )
        self.bm25_retriever = BM25Retriever.from_documents(self.chunks, k=self.bm25_k)

    def hybrid_search(self, query: str, top_k: int = 3) -> List[Document]:
        vector_docs = self.vector_retriever.invoke(query)
        bm25_docs = self.bm25_retriever.invoke(query)
        return self._rrf_rerank(vector_docs, bm25_docs)[:top_k]

    def metadata_filtered_search(self, query: str, filters: Dict[str, Any], top_k: int = 5) -> List[Document]:
        docs = self.hybrid_search(query, top_k * 3)
        filtered_docs = []
        for doc in docs:
            if self._metadata_matches(doc.metadata, filters):
                filtered_docs.append(doc)
                if len(filtered_docs) >= top_k:
                    break
        return filtered_docs

    def _rrf_rerank(self, vector_docs: List[Document], bm25_docs: List[Document], k: int = 60) -> List[Document]:
        doc_scores: Dict[str, float] = {}
        doc_objects: Dict[str, Document] = {}

        for rank, doc in enumerate(vector_docs):
            doc_key = self._document_key(doc)
            doc_objects[doc_key] = doc
            doc_scores[doc_key] = doc_scores.get(doc_key, 0.0) + 1.0 / (k + rank + 1)

        for rank, doc in enumerate(bm25_docs):
            doc_key = self._document_key(doc)
            doc_objects[doc_key] = doc
            doc_scores[doc_key] = doc_scores.get(doc_key, 0.0) + 1.0 / (k + rank + 1)

        reranked_docs = []
        for doc_key, final_score in sorted(doc_scores.items(), key=lambda item: item[1], reverse=True):
            doc = doc_objects[doc_key]
            doc.metadata["rrf_score"] = final_score
            reranked_docs.append(doc)

        logger.info(
            "RRF rerank complete: dense=%s bm25=%s merged=%s",
            len(vector_docs),
            len(bm25_docs),
            len(reranked_docs),
        )
        return reranked_docs

    def _document_key(self, doc: Document) -> str:
        return (
            doc.metadata.get("chunk_id")
            or doc.metadata.get("content_hash")
            or f"{doc.metadata.get('doc_id', '')}:{doc.metadata.get('chunk_index', '')}"
            or doc.page_content
        )

    def _metadata_matches(self, metadata: Dict[str, Any], filters: Dict[str, Any]) -> bool:
        for key, value in filters.items():
            if key not in metadata:
                return False
            if isinstance(value, list):
                if metadata[key] not in value:
                    return False
            elif metadata[key] != value:
                return False
        return True
