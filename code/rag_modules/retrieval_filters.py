import re
from dataclasses import dataclass
from typing import Dict, List, Tuple

from langchain_core.documents import Document


NOISE_PATTERNS = [
    "重要声明",
    "投资评级说明",
    "免责声明",
    "版权声明",
    "市场有风险",
    "本报告仅供",
    "未经.*授权",
    "联系方式",
]


@dataclass
class RetrievalSignals:
    company_hints: List[str]
    term_hints: List[str]
    metric_hints: List[str]
    section_hints: List[str]
    doc_type_hints: List[str]
    years: List[str]


def classify_noise_chunk(doc: Document, min_chars: int = 80) -> Tuple[bool, str]:
    text = _combined_text(doc)
    if len(doc.page_content.strip()) < min_chars:
        return True, "too_short"
    if _report_watermark_ratio(text) > 0.08:
        return True, "watermark_heavy"
    for pattern in NOISE_PATTERNS:
        if re.search(pattern, text, flags=re.IGNORECASE):
            return True, f"noise_pattern:{pattern}"
    return False, ""


def metadata_boost_score(doc: Document, signals: RetrievalSignals) -> float:
    metadata = doc.metadata
    text = _combined_text(doc)
    heading_text = _heading_text(metadata)
    score = 0.0

    for company in signals.company_hints:
        if company in str(metadata.get("file_name", "")):
            score += 0.10
        if company in text:
            score += 0.03

    for term in signals.metric_hints:
        if term in text:
            score += 0.012
        if term in heading_text:
            score += 0.025

    for section in signals.section_hints:
        if section in heading_text:
            score += 0.04
        elif section in text:
            score += 0.015

    for doc_type in signals.doc_type_hints:
        if doc_type == str(metadata.get("doc_type", "")):
            score += 0.015

    for year in signals.years:
        if year in text:
            score += 0.008

    return min(score, 0.18)


def attach_debug_metadata(
    doc: Document,
    *,
    filter_reason: str = "",
    metadata_boost: float = 0.0,
) -> Document:
    doc.metadata["filter_reason"] = filter_reason
    doc.metadata["metadata_boost_score"] = metadata_boost
    return doc


def _combined_text(doc: Document) -> str:
    metadata = doc.metadata
    parts = [
        str(metadata.get("file_name", "")),
        str(metadata.get("doc_type", "")),
        _heading_text(metadata),
        doc.page_content,
    ]
    return "\n".join(parts)


def _heading_text(metadata: Dict) -> str:
    headings = metadata.get("headings") or []
    if isinstance(headings, list):
        return " ".join(str(item) for item in headings)
    return str(headings)


def _report_watermark_ratio(text: str) -> float:
    normalized = text.lower()
    return normalized.count("report") / max(len(normalized), 1)
