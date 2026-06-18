import logging
from typing import Any, Dict, Iterable, List, Optional

from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document

from .query_processing import QueryExpansionResult, expand_financial_query
from .rerank import BaseReranker, NoopReranker, RerankConfig, create_reranker
from .retrieval_filters import (
    RetrievalSignals,
    attach_debug_metadata,
    classify_noise_chunk,
    metadata_boost_score,
)


logger = logging.getLogger(__name__)


class RetrievalOptimizationModule:
    """Hybrid retrieval with optional financial query expansion and reranking."""

    def __init__(
        self,
        vectorstore: Any,
        chunks: List[Document],
        dense_k: int = 8,
        bm25_k: int = 8,
        retrieval_candidate_k: int = 30,
        query_expansion_enabled: bool = True,
        noise_filter_enabled: bool = True,
        metadata_boost_enabled: bool = True,
        rerank_enabled: bool = True,
        rerank_config: Optional[RerankConfig] = None,
    ):
        self.vectorstore = vectorstore
        self.chunks = chunks
        self.dense_k = dense_k
        self.bm25_k = bm25_k
        self.retrieval_candidate_k = retrieval_candidate_k
        self.query_expansion_enabled = query_expansion_enabled
        self.noise_filter_enabled = noise_filter_enabled
        self.metadata_boost_enabled = metadata_boost_enabled
        self.rerank_enabled = rerank_enabled
        self.rerank_config = rerank_config or RerankConfig(provider="none")
        self.reranker: BaseReranker = NoopReranker()
        self.last_debug: Dict[str, Any] = {}
        self.setup_retrievers()
        self.setup_reranker()

    def setup_retrievers(self):
        logger.info("Setting up dense and BM25 retrievers.")
        self.vector_retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.dense_k},
        )
        self.bm25_retriever = BM25Retriever.from_documents(self.chunks, k=self.bm25_k)

    def setup_reranker(self):
        if not self.rerank_enabled:
            self.reranker = NoopReranker()
            return
        try:
            self.reranker = create_reranker(self.rerank_config)
        except Exception as exc:
            if self.rerank_config.fail_open:
                logger.warning("Reranker init failed; falling back to RRF order: %s", exc)
                self.reranker = NoopReranker()
            else:
                raise

    def hybrid_search(self, query: str, top_k: int = 3) -> List[Document]:
        vector_docs = self.vector_retriever.invoke(query)
        bm25_docs = self.bm25_retriever.invoke(query)
        reranked = self._rrf_rerank([vector_docs, bm25_docs])[:top_k]
        self.last_debug = {
            "mode": "basic",
            "rerank_enabled": False,
            "expanded_queries": [query],
            "query_plan": {"original_query": query, "expanded_queries": [query]},
            "dense_candidates": vector_docs,
            "bm25_candidates": bm25_docs,
            "rrf_candidates": reranked,
            "final_docs": reranked,
        }
        return reranked

    def dense_search(self, query: str, top_k: int = 5) -> List[Document]:
        docs = self.vectorstore.similarity_search(query, k=top_k)
        for rank, doc in enumerate(docs, 1):
            doc.metadata["retrieval_sources"] = [f"dense:rank{rank}"]
        self.last_debug = {
            "mode": "dense_only",
            "rerank_enabled": False,
            "expanded_queries": [query],
            "query_plan": {"original_query": query, "expanded_queries": [query]},
            "dense_candidates": docs,
            "bm25_candidates": [],
            "rrf_candidates": [],
            "filtered_candidates": [],
            "rerank_candidates": [],
            "final_docs": docs,
        }
        return docs

    def enhanced_search(self, query: str, top_k: int = 8) -> List[Document]:
        expansion = expand_financial_query(query, enabled=self.query_expansion_enabled)
        dense_groups = []
        bm25_groups = []
        for expanded_query in expansion.expanded_queries:
            dense_groups.append(self.vector_retriever.invoke(expanded_query))
            bm25_groups.append(self.bm25_retriever.invoke(expanded_query))

        group_labels = [
            f"dense:q{index + 1}"
            for index in range(len(dense_groups))
        ] + [
            f"bm25:q{index + 1}"
            for index in range(len(bm25_groups))
        ]
        rrf_candidates = self._rrf_rerank(dense_groups + bm25_groups, group_labels=group_labels)
        filtered_candidates = self._filter_and_boost(rrf_candidates, expansion)
        candidates = filtered_candidates[: self.retrieval_candidate_k]
        final_docs = self._rerank(query, candidates, top_k)

        self.last_debug = {
            "mode": "enhanced",
            "rerank_enabled": self.rerank_enabled,
            "expanded_queries": expansion.expanded_queries,
            "query_plan": expansion.query_plan.to_dict(),
            "dense_candidates": self._flatten(dense_groups),
            "bm25_candidates": self._flatten(bm25_groups),
            "rrf_candidates": rrf_candidates,
            "filtered_candidates": filtered_candidates,
            "rerank_candidates": candidates,
            "final_docs": final_docs,
        }
        return final_docs

    def metadata_filtered_search(self, query: str, filters: Dict[str, Any], top_k: int = 5) -> List[Document]:
        docs = self.enhanced_search(query, top_k * 3)
        filtered_docs = []
        for doc in docs:
            if self._metadata_matches(doc.metadata, filters):
                filtered_docs.append(doc)
                if len(filtered_docs) >= top_k:
                    break
        return filtered_docs

    def _rerank(self, query: str, candidates: List[Document], top_k: int) -> List[Document]:
        if not self.rerank_enabled:
            return NoopReranker().rerank(query, candidates, top_k)
        try:
            return self.reranker.rerank(query, candidates, top_k)
        except Exception as exc:
            if self.rerank_config.fail_open:
                logger.warning("Rerank failed; falling back to RRF order: %s", exc)
                return NoopReranker().rerank(query, candidates, top_k)
            raise

    def _filter_and_boost(
        self,
        docs: List[Document],
        expansion: QueryExpansionResult,
    ) -> List[Document]:
        signals = RetrievalSignals(
            company_hints=expansion.company_hints,
            term_hints=expansion.term_hints,
            metric_hints=expansion.metric_hints,
            section_hints=expansion.section_hints,
            doc_type_hints=expansion.doc_type_hints,
            years=expansion.years,
        )
        kept = []
        dropped = []
        for doc in docs:
            is_noise, reason = classify_noise_chunk(doc)
            boost = metadata_boost_score(doc, signals) if self.metadata_boost_enabled else 0.0
            attach_debug_metadata(doc, filter_reason=reason, metadata_boost=boost)
            if self.noise_filter_enabled and is_noise and boost <= 0:
                dropped.append(doc)
                continue
            doc.metadata["combined_score"] = float(doc.metadata.get("rrf_score") or 0.0) + boost
            kept.append(doc)

        kept.sort(key=lambda item: item.metadata.get("combined_score", 0.0), reverse=True)
        logger.info("Enhanced retrieval filter: kept=%s dropped=%s", len(kept), len(dropped))
        return kept

    def _rrf_rerank(
        self,
        doc_groups: List[List[Document]],
        k: int = 60,
        group_labels: Optional[List[str]] = None,
    ) -> List[Document]:
        doc_scores: Dict[str, float] = {}
        doc_objects: Dict[str, Document] = {}

        for group_index, docs in enumerate(doc_groups):
            group_label = (
                group_labels[group_index]
                if group_labels and group_index < len(group_labels)
                else f"group{group_index}"
            )
            for rank, doc in enumerate(docs):
                doc_key = self._document_key(doc)
                doc_objects[doc_key] = doc
                doc_scores[doc_key] = doc_scores.get(doc_key, 0.0) + 1.0 / (k + rank + 1)
                doc.metadata.setdefault("retrieval_sources", [])
                doc.metadata["retrieval_sources"].append(f"{group_label}:rank{rank + 1}")

        reranked_docs = []
        for doc_key, final_score in sorted(doc_scores.items(), key=lambda item: item[1], reverse=True):
            doc = doc_objects[doc_key]
            doc.metadata["rrf_score"] = final_score
            reranked_docs.append(doc)

        logger.info(
            "RRF rerank complete: groups=%s merged=%s",
            len(doc_groups),
            len(reranked_docs),
        )
        return reranked_docs

    def _flatten(self, groups: Iterable[List[Document]]) -> List[Document]:
        flattened = []
        for group in groups:
            flattened.extend(group)
        return flattened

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
