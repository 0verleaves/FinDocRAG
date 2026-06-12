import json
import logging
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import List, Optional

from langchain_core.documents import Document

from .embeddings import read_api_key


logger = logging.getLogger(__name__)


@dataclass
class RerankConfig:
    provider: str = "siliconflow"
    model: str = "BAAI/bge-reranker-v2-m3"
    base_url: str = "https://api.siliconflow.cn/v1"
    api_key_file: str = "./siliconflow_api_key.txt"
    timeout_seconds: int = 120
    max_retries: int = 3
    retry_backoff_seconds: float = 2.0
    document_max_chars: int = 2000
    fail_open: bool = True


class BaseReranker:
    def rerank(self, query: str, docs: List[Document], top_k: int) -> List[Document]:
        raise NotImplementedError


class NoopReranker(BaseReranker):
    def rerank(self, query: str, docs: List[Document], top_k: int) -> List[Document]:
        for rank, doc in enumerate(docs[:top_k], 1):
            doc.metadata["rerank_rank"] = rank
            doc.metadata["rerank_score"] = doc.metadata.get("combined_score", doc.metadata.get("rrf_score"))
            doc.metadata["rerank_provider"] = "none"
        return docs[:top_k]


class SiliconFlowReranker(BaseReranker):
    def __init__(self, config: RerankConfig):
        self.config = config
        self.api_key = read_api_key("SILICONFLOW_API_KEY", config.api_key_file)
        if not self.api_key:
            raise ValueError("请设置 SILICONFLOW_API_KEY 环境变量，或在 code/siliconflow_api_key.txt 中填写。")

    def rerank(self, query: str, docs: List[Document], top_k: int) -> List[Document]:
        if not docs:
            return []

        documents = [self._document_text(doc) for doc in docs]
        payload = {
            "model": self.config.model,
            "query": query,
            "documents": documents,
            "top_n": len(docs),
            "return_documents": False,
        }
        response = self._post_json(payload)
        results = response.get("results") or []
        ranked_docs = []
        seen = set()
        for rank, item in enumerate(results, 1):
            index = item.get("index")
            if index is None or index < 0 or index >= len(docs):
                continue
            doc = docs[index]
            doc.metadata["rerank_rank"] = rank
            doc.metadata["rerank_score"] = item.get("relevance_score")
            doc.metadata["rerank_combined_score"] = self._combined_score(doc, item.get("relevance_score"))
            doc.metadata["rerank_provider"] = "siliconflow"
            seen.add(index)
            ranked_docs.append(doc)

        for index, doc in enumerate(docs):
            if index in seen:
                continue
            doc.metadata["rerank_rank"] = len(ranked_docs) + 1
            doc.metadata["rerank_score"] = None
            doc.metadata["rerank_combined_score"] = self._combined_score(doc, None)
            doc.metadata["rerank_provider"] = "siliconflow_unreturned"
            ranked_docs.append(doc)

        ranked_docs.sort(key=lambda item: item.metadata.get("rerank_combined_score", 0.0), reverse=True)
        for rank, doc in enumerate(ranked_docs, 1):
            doc.metadata["rerank_rank"] = rank

        logger.info("SiliconFlow reranked %s candidates to top %s.", len(docs), len(ranked_docs))
        return ranked_docs[:top_k]

    def _combined_score(self, doc: Document, rerank_score: Optional[float]) -> float:
        base_score = float(rerank_score) if rerank_score is not None else 0.0
        metadata_boost = float(doc.metadata.get("metadata_boost_score") or 0.0)
        return base_score + min(metadata_boost, 0.18) * 0.1

    def _post_json(self, payload: dict) -> dict:
        last_error: Optional[Exception] = None
        url = self.config.base_url.rstrip("/") + "/rerank"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        for attempt in range(1, self.config.max_retries + 2):
            request = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            try:
                start = time.perf_counter()
                with urllib.request.urlopen(request, timeout=self.config.timeout_seconds) as response:
                    data = json.loads(response.read().decode("utf-8"))
                logger.info(
                    "SiliconFlow rerank request completed: docs=%s elapsed=%.2fs",
                    len(payload.get("documents", [])),
                    time.perf_counter() - start,
                )
                return data
            except Exception as exc:
                last_error = exc
                if not self._should_retry(exc) or attempt > self.config.max_retries:
                    break
                sleep_seconds = self.config.retry_backoff_seconds * attempt
                logger.warning(
                    "SiliconFlow rerank failed on attempt %s/%s: %s; retrying in %.1fs",
                    attempt,
                    self.config.max_retries + 1,
                    exc,
                    sleep_seconds,
                )
                time.sleep(sleep_seconds)
        raise RuntimeError(f"SiliconFlow rerank request failed: {last_error}") from last_error

    def _document_text(self, doc: Document) -> str:
        metadata = doc.metadata
        prefix = (
            f"文件: {metadata.get('file_name', '')}\n"
            f"页码: {metadata.get('page_start', '')}-{metadata.get('page_end', '')}\n"
            f"标题: {' > '.join(str(item) for item in metadata.get('headings', []) or [])}\n"
        )
        text = doc.page_content.strip()
        return (prefix + text)[: self.config.document_max_chars]

    def _should_retry(self, exc: Exception) -> bool:
        if isinstance(exc, urllib.error.HTTPError):
            return exc.code in {429, 503, 504}
        return isinstance(exc, (urllib.error.URLError, TimeoutError))


def create_reranker(config: RerankConfig) -> BaseReranker:
    if not config.provider or config.provider == "none":
        return NoopReranker()
    if config.provider == "siliconflow":
        return SiliconFlowReranker(config)
    raise ValueError(f"Unsupported rerank provider: {config.provider}")
