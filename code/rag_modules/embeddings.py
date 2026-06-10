import logging
import math
import os
import time
from pathlib import Path
from typing import List, Optional

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI, RateLimitError


logger = logging.getLogger(__name__)


class SiliconFlowEmbeddings(Embeddings):
    """LangChain-compatible embeddings client for SiliconFlow."""

    def __init__(
        self,
        model_name: str,
        api_key: str,
        base_url: str,
        embedding_dimension: int,
        timeout_seconds: int = 120,
        max_retries: int = 3,
        retry_backoff_seconds: float = 2.0,
    ):
        self.model_name = model_name
        self.embedding_dimension = embedding_dimension
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout_seconds,
            max_retries=0,
        )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        start = time.perf_counter()
        embeddings = self._create_embeddings(texts)
        logger.info(
            "SiliconFlow embedded batch: size=%s elapsed=%.2fs",
            len(texts),
            time.perf_counter() - start,
        )
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        return self._create_embeddings([text])[0]

    def _create_embeddings(self, texts: List[str]) -> List[List[float]]:
        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 2):
            try:
                response = self.client.embeddings.create(
                    model=self.model_name,
                    input=texts,
                    encoding_format="float",
                )
                ordered_items = sorted(response.data, key=lambda item: item.index)
                embeddings = [self._normalize_vector(list(item.embedding)) for item in ordered_items]
                self._validate_embeddings(embeddings, len(texts))
                return embeddings
            except Exception as exc:
                last_error = exc
                if not self._should_retry(exc) or attempt > self.max_retries:
                    break
                sleep_seconds = self.retry_backoff_seconds * attempt
                logger.warning(
                    "SiliconFlow embedding request failed on attempt %s/%s: %s; retrying in %.1fs",
                    attempt,
                    self.max_retries + 1,
                    exc,
                    sleep_seconds,
                )
                time.sleep(sleep_seconds)
        raise RuntimeError(f"SiliconFlow embedding request failed: {last_error}") from last_error

    def _validate_embeddings(self, embeddings: List[List[float]], expected_count: int) -> None:
        if len(embeddings) != expected_count:
            raise ValueError(
                f"SiliconFlow returned {len(embeddings)} embeddings, expected {expected_count}."
            )
        for index, embedding in enumerate(embeddings):
            if len(embedding) != self.embedding_dimension:
                raise ValueError(
                    "SiliconFlow embedding dimension mismatch at index "
                    f"{index}: actual={len(embedding)} expected={self.embedding_dimension}."
                )

    def _normalize_vector(self, vector: List[float]) -> List[float]:
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            return vector
        return [value / norm for value in vector]

    def _should_retry(self, exc: Exception) -> bool:
        if isinstance(exc, (APIConnectionError, APITimeoutError, RateLimitError)):
            return True
        if isinstance(exc, APIStatusError):
            return exc.status_code in {429, 503, 504}
        return False


def read_api_key(env_name: str, key_file: str) -> Optional[str]:
    env_value = os.getenv(env_name)
    if env_value:
        return env_value.strip()

    path = Path(key_file)
    if not path.exists():
        return None
    content = path.read_text(encoding="utf-8").strip()
    if not content or "请在这里填写" in content:
        return None
    prefix = f"{env_name}="
    if content.startswith(prefix):
        content = content.split("=", 1)[1].strip().strip('"').strip("'")
    return content or None


def create_embeddings(
    provider: str,
    model_name: str,
    embedding_dimension: int,
    embedding_device: str,
    base_url: str,
    api_key_file: str,
    timeout_seconds: int,
    max_retries: int,
    retry_backoff_seconds: float,
) -> Embeddings:
    if provider == "local_huggingface":
        logger.info("Initializing local HuggingFace embedding model: %s", model_name)
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": embedding_device},
            encode_kwargs={"normalize_embeddings": True},
        )

    if provider == "siliconflow":
        logger.info("Initializing SiliconFlow embedding model: %s base_url=%s", model_name, base_url)
        api_key = read_api_key("SILICONFLOW_API_KEY", api_key_file)
        if not api_key:
            raise ValueError(
                "请设置 SILICONFLOW_API_KEY 环境变量，或在 code/siliconflow_api_key.txt 中填写。"
            )
        return SiliconFlowEmbeddings(
            model_name=model_name,
            api_key=api_key,
            base_url=base_url,
            embedding_dimension=embedding_dimension,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
        )

    raise ValueError(f"Unsupported embedding provider: {provider}")
