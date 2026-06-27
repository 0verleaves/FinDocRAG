import json
import logging
import re
import hashlib
from pathlib import Path
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from rag_modules.generation_integration import (
    API_KEY_FILE,
    DEEPSEEK_API_KEY_FILE,
    DeepSeekChat,
    KimiChat,
    load_deepseek_api_key,
    load_llm_api_key,
)


logger = logging.getLogger(__name__)


CONTEXT_JUDGE_PROMPT_VERSION = "context_quality_ragas_v1"


JUDGE_PROMPT = """你是金融 RAG 系统的评估员。请只根据给定问题、检索上下文和模型回答打分。

评分维度：
1. faithfulness：回答中的事实、数字、结论是否能被上下文支持。0 表示大量幻觉，1 表示完全忠实。
2. answer_relevance：回答是否直接、完整地回答用户问题。0 表示答非所问，1 表示完全相关。

请返回严格 JSON，不要输出 Markdown：
{{
  "faithfulness": 0.0,
  "answer_relevance": 0.0,
  "reason": "一句中文说明"
}}
"""


CONTEXT_JUDGE_PROMPT = """你是金融 RAG 系统的检索上下文评估员。请评估 top-k 检索上下文本身，不评价模型回答。

任务：
1. 判断每个 chunk 是否包含回答问题所需的信息，或能支持 expected_claims / expected_numbers。
2. 判断每个 expected_claim 和 expected_number 是否能由检索上下文支持。

规则：
- 只根据给定 chunks 判断，不使用外部知识。
- 金融数值题要关注年份、单位、指标名称和公司/文件是否匹配。
- 相邻页、续表、摘要页只要能支持问题或标准要点，就可以判为 relevant。
- supporting_ranks 只能使用给定 chunk 的 rank。
- 不要自行计算 Context Precision 或 Context Recall；最终分数由程序按照 RAGAS 风格公式计算。
- 返回严格 JSON，不要输出 Markdown。

JSON 格式：
{{
  "chunk_judgments": [
    {{"rank": 1, "relevant": true, "reason": "一句中文原因"}}
  ],
  "claim_coverage": [
    {{"claim": "标准要点", "supported": true, "supporting_ranks": [1]}}
  ],
  "number_coverage": [
    {{"label": "指标名", "value": "数值", "supported": true, "supporting_ranks": [1]}}
  ],
  "reason": "一句中文总体说明"
}}
"""


class LLMJudge:
    def __init__(
        self,
        provider: str = "moonshot",
        model_name: str = "kimi-k2.5",
        base_url: str = "https://api.moonshot.cn/v1",
        api_key_file: Optional[str] = None,
        thinking_enabled: bool = False,
        timeout_seconds: int = 120,
        max_retries: int = 3,
        max_tokens: int = 1024,
        cache_dir: Optional[Path] = None,
    ):
        self.provider = provider
        self.model_name = model_name
        self.cache_dir = cache_dir or Path(__file__).resolve().parent / "judge_cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        if provider == "moonshot":
            api_key = load_llm_api_key("moonshot", Path(api_key_file or API_KEY_FILE))
            if not api_key:
                raise ValueError("请设置 MOONSHOT_API_KEY 环境变量，或在 code/api_key.txt 中填写。")
            self.llm = KimiChat(
                model=model_name,
                max_tokens=max_tokens,
                moonshot_api_key=api_key,
                base_url=base_url,
                timeout=timeout_seconds,
                max_retries=max_retries,
            )
        elif provider == "deepseek":
            api_key = load_deepseek_api_key(api_key_file or str(DEEPSEEK_API_KEY_FILE))
            if not api_key:
                raise ValueError("请设置 DEEPSEEK_API_KEY 环境变量，或在 code/deepseek_api_key.txt 中填写。")
            self.llm = DeepSeekChat(
                model=model_name,
                max_tokens=max_tokens,
                api_key=api_key,
                base_url=base_url,
                timeout=timeout_seconds,
                max_retries=max_retries,
                model_kwargs={
                    "extra_body": {
                        "thinking": {
                            "type": "enabled" if thinking_enabled else "disabled"
                        }
                    }
                },
            )
        else:
            raise ValueError(f"Unsupported judge provider: {provider}")
        self.answer_prompt = ChatPromptTemplate.from_messages([
            ("system", JUDGE_PROMPT),
            (
                "human",
                "问题:\n{question}\n\n检索上下文:\n{context}\n\n模型回答:\n{answer}",
            ),
        ])
        self.context_prompt = ChatPromptTemplate.from_messages([
            ("system", CONTEXT_JUDGE_PROMPT),
            (
                "human",
                "问题:\n{question}\n\nanswerable: {answerable}\n\nexpected_claims:\n{expected_claims}\n\nexpected_numbers:\n{expected_numbers}\n\nchunks:\n{chunks}",
            ),
        ])

    def evaluate(self, question: str, docs: List[Document], answer: str) -> Dict[str, Any]:
        context = _compact_context(docs)
        chain = self.answer_prompt | self.llm | StrOutputParser()
        raw = chain.invoke({"question": question, "context": context, "answer": answer})
        parsed = _parse_json(raw)
        return {
            "faithfulness": _clamp_score(parsed.get("faithfulness")),
            "answer_relevance": _clamp_score(parsed.get("answer_relevance")),
            "reason": parsed.get("reason", ""),
            "raw": raw,
        }

    def evaluate_context_quality(
        self,
        case: Dict[str, Any],
        docs: List[Document],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        ranked_docs = docs[:top_k]
        cache_key = self._context_cache_key(case, ranked_docs)
        cache_path = self.cache_dir / f"{cache_key}.json"
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            cached["cache_hit"] = True
            return cached

        payload = {
            "question": case.get("question", ""),
            "answerable": bool(case.get("answerable", True)),
            "expected_claims": json.dumps(case.get("expected_claims") or [], ensure_ascii=False, indent=2),
            "expected_numbers": json.dumps(case.get("expected_numbers") or [], ensure_ascii=False, indent=2),
            "chunks": _context_chunks(ranked_docs),
        }
        chain = self.context_prompt | self.llm | StrOutputParser()
        raw = chain.invoke(payload)
        parsed = _parse_json(raw)
        normalized = _normalize_context_quality(parsed, case, ranked_docs)
        normalized.update({
            "raw": raw,
            "judge_model": self.model_name,
            "judge_provider": self.provider,
            "prompt_version": CONTEXT_JUDGE_PROMPT_VERSION,
            "cache_hit": False,
        })
        cache_path.write_text(json.dumps(normalized, ensure_ascii=False, indent=2), encoding="utf-8")
        return normalized

    def _context_cache_key(self, case: Dict[str, Any], docs: List[Document]) -> str:
        doc_fingerprints = []
        for rank, doc in enumerate(docs, 1):
            metadata = doc.metadata
            doc_fingerprints.append({
                "rank": rank,
                "chunk_id": metadata.get("chunk_id"),
                "content_hash": metadata.get("content_hash"),
                "file_name": metadata.get("file_name"),
                "page_start": metadata.get("page_start"),
                "page_end": metadata.get("page_end"),
                "text_hash": hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest(),
            })
        key_payload = {
            "prompt_version": CONTEXT_JUDGE_PROMPT_VERSION,
            "judge_provider": self.provider,
            "judge_model": self.model_name,
            "case_id": case.get("id"),
            "question": case.get("question"),
            "answerable": case.get("answerable", True),
            "expected_claims": case.get("expected_claims") or [],
            "expected_numbers": case.get("expected_numbers") or [],
            "docs": doc_fingerprints,
        }
        raw = json.dumps(key_payload, ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class SkippedJudge:
    def evaluate(self, question: str, docs: List[Document], answer: str) -> Dict[str, Any]:
        return {
            "faithfulness": "skipped",
            "answer_relevance": "skipped",
            "reason": "judge disabled",
        }

    def evaluate_context_quality(
        self,
        case: Dict[str, Any],
        docs: List[Document],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        return {
            "context_precision": "skipped",
            "context_recall": "skipped",
            "chunk_judgments": [],
            "claim_coverage": [],
            "number_coverage": [],
            "reason": "judge disabled",
        }


def create_judge(
    enabled: bool,
    provider: str = "moonshot",
    model_name: str = "kimi-k2.5",
    base_url: str = "https://api.moonshot.cn/v1",
    api_key_file: Optional[str] = None,
    thinking_enabled: bool = False,
    timeout_seconds: int = 120,
    max_retries: int = 3,
):
    if not enabled:
        return SkippedJudge()
    return LLMJudge(
        provider=provider,
        model_name=model_name,
        base_url=base_url,
        api_key_file=api_key_file,
        thinking_enabled=thinking_enabled,
        timeout_seconds=timeout_seconds,
        max_retries=max_retries,
    )


def _compact_context(docs: List[Document], max_chars: int = 6000) -> str:
    parts = []
    total = 0
    for index, doc in enumerate(docs, 1):
        metadata = doc.metadata
        header = (
            f"[{index}] {metadata.get('file_name')} "
            f"p.{metadata.get('page_start')}-{metadata.get('page_end') or metadata.get('page_start')} "
            f"chunk_id={metadata.get('chunk_id')}"
        )
        content = " ".join(doc.page_content.split())
        block = f"{header}\n{content}\n"
        remaining = max_chars - total
        if remaining <= 0:
            break
        if len(block) > remaining:
            block = block[:remaining]
        parts.append(block)
        total += len(block)
    return "\n---\n".join(parts)


def _context_chunks(docs: List[Document], max_chars_per_chunk: int = 1200, max_chars: int = 8000) -> str:
    parts = []
    total = 0
    for rank, doc in enumerate(docs, 1):
        metadata = doc.metadata
        headings = metadata.get("headings") or []
        if isinstance(headings, list):
            heading_text = " > ".join(str(item) for item in headings)
        else:
            heading_text = str(headings)
        content = " ".join(doc.page_content.split())[:max_chars_per_chunk]
        block = (
            f"[{rank}]\n"
            f"file_name: {metadata.get('file_name')}\n"
            f"page: {metadata.get('page_start')}-{metadata.get('page_end') or metadata.get('page_start')}\n"
            f"doc_type: {metadata.get('doc_type')}\n"
            f"headings: {heading_text}\n"
            f"content: {content}\n"
        )
        remaining = max_chars - total
        if remaining <= 0:
            break
        if len(block) > remaining:
            block = block[:remaining]
        parts.append(block)
        total += len(block)
    return "\n---\n".join(parts)


def _normalize_context_quality(
    parsed: Dict[str, Any],
    case: Dict[str, Any],
    docs: List[Document],
) -> Dict[str, Any]:
    chunk_count = len(docs)
    chunk_judgments = _normalize_chunk_judgments(parsed.get("chunk_judgments"), chunk_count)
    claim_coverage = _normalize_claim_coverage(parsed.get("claim_coverage"), case.get("expected_claims") or [])
    number_coverage = _normalize_number_coverage(parsed.get("number_coverage"), case.get("expected_numbers") or [])

    context_precision = _ragas_context_precision(chunk_judgments)
    context_recall = _ragas_context_recall(claim_coverage, number_coverage)

    return {
        "context_precision": context_precision,
        "context_recall": context_recall,
        "chunk_judgments": chunk_judgments,
        "claim_coverage": claim_coverage,
        "number_coverage": number_coverage,
        "reason": parsed.get("reason", ""),
    }


def _normalize_chunk_judgments(value: Any, chunk_count: int) -> List[Dict[str, Any]]:
    if not isinstance(value, list):
        return []
    result = []
    seen = set()
    for item in value:
        if not isinstance(item, dict):
            continue
        try:
            rank = int(item.get("rank"))
        except (TypeError, ValueError):
            continue
        if rank < 1 or rank > chunk_count or rank in seen:
            continue
        seen.add(rank)
        result.append({
            "rank": rank,
            "relevant": bool(item.get("relevant")),
            "reason": str(item.get("reason") or ""),
        })
    return sorted(result, key=lambda item: item["rank"])


def _ragas_context_precision(chunk_judgments: List[Dict[str, Any]]) -> Optional[float]:
    if not chunk_judgments:
        return None

    relevant_count = 0
    precision_sum = 0.0
    for item in sorted(chunk_judgments, key=lambda entry: int(entry.get("rank") or 0)):
        rank = int(item.get("rank") or 0)
        if rank <= 0:
            continue
        if item.get("relevant"):
            relevant_count += 1
            precision_sum += relevant_count / rank

    if relevant_count == 0:
        return 0.0
    return precision_sum / relevant_count


def _ragas_context_recall(
    claim_coverage: List[Dict[str, Any]],
    number_coverage: List[Dict[str, Any]],
) -> Optional[float]:
    expected_items = claim_coverage + number_coverage
    if not expected_items:
        return None
    supported_count = sum(1 for item in expected_items if item.get("supported"))
    return supported_count / len(expected_items)


def _normalize_claim_coverage(value: Any, expected_claims: List[str]) -> List[Dict[str, Any]]:
    raw_items = value if isinstance(value, list) else []
    result = []
    for index, claim in enumerate(expected_claims):
        raw = raw_items[index] if index < len(raw_items) and isinstance(raw_items[index], dict) else {}
        result.append({
            "claim": str(raw.get("claim") or claim),
            "supported": bool(raw.get("supported")),
            "supporting_ranks": _normalize_ranks(raw.get("supporting_ranks")),
        })
    return result


def _normalize_number_coverage(value: Any, expected_numbers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    raw_items = value if isinstance(value, list) else []
    result = []
    for index, number in enumerate(expected_numbers):
        raw = raw_items[index] if index < len(raw_items) and isinstance(raw_items[index], dict) else {}
        result.append({
            "label": str(raw.get("label") or number.get("label") or ""),
            "value": str(raw.get("value") or number.get("value") or ""),
            "supported": bool(raw.get("supported")),
            "supporting_ranks": _normalize_ranks(raw.get("supporting_ranks")),
        })
    return result


def _normalize_ranks(value: Any) -> List[int]:
    if not isinstance(value, list):
        return []
    ranks = []
    for item in value:
        try:
            rank = int(item)
        except (TypeError, ValueError):
            continue
        if rank > 0 and rank not in ranks:
            ranks.append(rank)
    return ranks


def _parse_json(raw: str) -> Dict[str, Any]:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise
        return json.loads(match.group(0))


def _clamp_score(value: Any) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(1.0, score))
