"""
Query-aware context assembly for financial RAG generation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from langchain_core.documents import Document

from .query_processing import build_financial_query_plan


@dataclass
class ContextAssemblyConfig:
    enabled: bool = True
    dedup_enabled: bool = True
    near_dedup_enabled: bool = True
    near_duplicate_threshold: float = 0.85
    noise_filter_enabled: bool = True
    adjacent_merge_enabled: bool = True
    adjacent_merge_max_docs: int = 2
    compression_enabled: bool = True
    max_chars: int = 8000
    top_n: int = 5
    per_chunk_max_chars: int = 1200
    min_chunk_chars_for_compression: int = 600
    sentence_top_n: int = 6
    keep_table_header: bool = True


@dataclass
class ContextAssemblyResult:
    docs: List[Document]
    debug: Dict[str, Any]


class ContextAssemblyModule:
    """Prepare retrieved chunks before they are injected into the prompt."""

    def __init__(self, config: Optional[ContextAssemblyConfig] = None):
        self.config = config or ContextAssemblyConfig()

    def assemble(self, query: str, docs: List[Document]) -> ContextAssemblyResult:
        original_count = len(docs)
        original_chars = sum(len(doc.page_content or "") for doc in docs)
        if not self.config.enabled:
            selected = docs[: self.config.top_n]
            return ContextAssemblyResult(
                docs=selected,
                debug=self._debug(
                    original_count,
                    len(selected),
                    original_chars,
                    sum(len(doc.page_content or "") for doc in selected),
                    exact_dropped=0,
                    near_dropped=0,
                    noise_dropped=0,
                    merged_count=0,
                    compressed_count=0,
                    truncated=False,
                ),
            )

        query_signals = self._query_signals(query)
        deduped, exact_dropped = self._exact_dedupe(docs)
        near_deduped, near_dropped = self._near_dedupe(deduped)
        filtered, noise_dropped = self._filter_noise(near_deduped, query_signals)
        merged, merged_count = self._merge_adjacent(filtered)
        ranked = self._stable_rank(merged)
        selected = ranked[: self.config.top_n]
        compressed, compressed_count = self._compress_docs(query_signals, selected)
        packed, truncated = self._enforce_budget(compressed)
        final_chars = sum(len(doc.page_content or "") for doc in packed)

        return ContextAssemblyResult(
            docs=packed,
            debug=self._debug(
                original_count,
                len(packed),
                original_chars,
                final_chars,
                exact_dropped=exact_dropped,
                near_dropped=near_dropped,
                noise_dropped=noise_dropped,
                merged_count=merged_count,
                compressed_count=compressed_count,
                truncated=truncated,
            ),
        )

    def _exact_dedupe(self, docs: Iterable[Document]) -> Tuple[List[Document], int]:
        if not self.config.dedup_enabled:
            return list(docs), 0
        seen = set()
        deduped = []
        dropped = 0
        for index, doc in enumerate(docs):
            key = doc.metadata.get("chunk_id") or doc.metadata.get("content_hash") or _normalize(doc.page_content)
            if key in seen:
                dropped += 1
                continue
            seen.add(key)
            deduped.append(doc)
        return deduped, dropped

    def _near_dedupe(self, docs: List[Document]) -> Tuple[List[Document], int]:
        if not self.config.near_dedup_enabled:
            return docs, 0
        kept: List[Document] = []
        fingerprints: List[str] = []
        dropped = 0
        for index, doc in enumerate(docs):
            fingerprint = _normalize(doc.page_content)[:2400]
            if any(self._similarity(fingerprint, existing) >= self.config.near_duplicate_threshold for existing in fingerprints):
                dropped += 1
                continue
            kept.append(doc)
            fingerprints.append(fingerprint)
        return kept, dropped

    def _filter_noise(self, docs: List[Document], signals: Sequence[str]) -> Tuple[List[Document], int]:
        if not self.config.noise_filter_enabled or len(docs) <= self.config.top_n:
            return docs, 0

        kept = []
        dropped = 0
        max_drops = max(0, len(docs) - self.config.top_n)
        for doc in docs:
            if dropped < max_drops and self._is_context_noise(doc, signals):
                dropped += 1
                continue
            kept.append(doc)
        return kept, dropped

    def _is_context_noise(self, doc: Document, signals: Sequence[str]) -> bool:
        content = doc.page_content or ""
        normalized = _normalize(content)
        signal_score = self._unit_score(content[:3000], signals)
        has_financial_evidence = bool(
            re.search(r"(?:19|20)\d{2}|[-+]?\d[\d,，]*(?:\.\d+)?\s*(?:%|％|亿元|万元|元|GWh|百分点)", content)
        )

        hard_noise_markers = [
            "免责声明",
            "重要声明",
            "法律声明",
            "分析师声明",
            "评级说明",
            "风险提示及免责条款",
            "本报告仅供",
            "联系人",
            "电子邮件",
            "联系电话",
        ]
        if any(marker in content for marker in hard_noise_markers) and signal_score < 2.0:
            return True

        watermark_count = normalized.count("report＠wind.com.cn") + normalized.count("report@wind.com.cn")
        if watermark_count >= 3 and signal_score < 2.0:
            return True

        dot_leader_count = len(re.findall(r"\.{8,}|…{4,}", content))
        if dot_leader_count >= 5 and signal_score < 2.0:
            return True

        if not has_financial_evidence and signal_score <= 0 and len(content) > 500:
            return True
        return False

    def _merge_adjacent(self, docs: List[Document]) -> Tuple[List[Document], int]:
        if not self.config.adjacent_merge_enabled or self.config.adjacent_merge_max_docs <= 1:
            return docs, 0

        used = set()
        merged_docs: List[Document] = []
        merged_count = 0
        for index, doc in enumerate(docs):
            if index in used:
                continue
            group_indexes = [index]
            for other_index in range(index + 1, len(docs)):
                if other_index in used:
                    continue
                if len(group_indexes) >= self.config.adjacent_merge_max_docs:
                    break
                if self._are_adjacent(doc, docs[other_index]):
                    group_indexes.append(other_index)
                    used.add(other_index)

            if len(group_indexes) == 1:
                merged_docs.append(doc)
                continue

            group = sorted((docs[item] for item in group_indexes), key=self._document_order_key)
            merged_docs.append(self._merge_group(group))
            merged_count += len(group) - 1
        return merged_docs, merged_count

    def _compress_docs(self, signals: Sequence[str], docs: List[Document]) -> Tuple[List[Document], int]:
        if not self.config.compression_enabled:
            return docs, 0

        compressed = []
        compressed_count = 0
        for doc in docs:
            content = (doc.page_content or "").strip()
            if len(content) < self.config.min_chunk_chars_for_compression:
                compressed.append(doc)
                continue
            new_content = self._compress_text(content, signals)
            if new_content and len(new_content) < len(content):
                compressed.append(self._copy_doc(doc, new_content, context_compressed=True))
                compressed_count += 1
            else:
                compressed.append(doc)
        return compressed, compressed_count

    def _compress_text(self, text: str, signals: Sequence[str]) -> str:
        table_header = self._table_header(text) if self.config.keep_table_header else ""
        units = self._split_units(text)
        if not units:
            return text[: self.config.per_chunk_max_chars].rstrip()

        scored_units = []
        for position, unit in enumerate(units):
            score = self._unit_score(unit, signals)
            if score > 0:
                scored_units.append((score, position, unit))

        if not scored_units:
            return text[: self.config.per_chunk_max_chars].rstrip()

        best_units = sorted(scored_units, key=lambda item: (-item[0], item[1]))[: self.config.sentence_top_n]
        best_units.sort(key=lambda item: item[1])
        selected = [item[2].strip() for item in best_units if item[2].strip()]
        if table_header and table_header not in selected:
            selected.insert(0, table_header)
        compressed = "\n".join(selected).strip()
        if len(compressed) > self.config.per_chunk_max_chars:
            compressed = compressed[: self.config.per_chunk_max_chars].rstrip() + "\n...（已按单条上下文长度截断）"
        return compressed

    def _enforce_budget(self, docs: List[Document]) -> Tuple[List[Document], bool]:
        packed = []
        current = 0
        truncated = False
        for index, doc in enumerate(docs):
            content = (doc.page_content or "").strip()
            if not content:
                continue
            reserve = 240
            available = self.config.max_chars - current - reserve
            if available <= 0:
                truncated = True
                break
            if len(content) > available:
                content = content[:available].rstrip() + "\n...（已按上下文总长度截断）"
                truncated = True
            packed.append(self._copy_doc(doc, content, context_budget_truncated=truncated))
            current += len(content) + reserve
            if current >= self.config.max_chars and index < len(docs) - 1:
                truncated = True
                break
        return packed, truncated

    def _stable_rank(self, docs: List[Document]) -> List[Document]:
        return sorted(docs, key=lambda doc: (-self._rank_score(doc), self._document_order_key(doc)))

    def _query_signals(self, query: str) -> List[str]:
        plan = build_financial_query_plan(query, enabled=True)
        signals = (
            plan.entities
            + plan.years
            + plan.metrics
            + plan.metric_hints
            + plan.section_hints
            + _tokens_from_query(query)
        )
        return _dedupe([signal for signal in signals if len(signal.strip()) >= 2])

    def _unit_score(self, unit: str, signals: Sequence[str]) -> float:
        normalized_unit = _normalize(unit)
        score = 0.0
        for signal in signals:
            if _normalize(signal) in normalized_unit:
                score += 2.0 if re.search(r"(?:19|20)\d{2}|%|％|收入|利润|毛利率|资产|负债|研发|募集", signal) else 1.0
        if re.search(r"(?:19|20)\d{2}|[-+]?\d[\d,，]*(?:\.\d+)?\s*(?:%|％|亿元|万元|元|GWh|百分点)", unit):
            score += 1.5
        if any(marker in unit for marker in ["主要系", "原因", "变动", "同比", "报告期"]):
            score += 1.0
        if self._looks_like_table_row(unit):
            score += 0.5
        return score

    def _split_units(self, text: str) -> List[str]:
        units = []
        for block in re.split(r"\n\s*\n+", text):
            block = block.strip()
            if not block:
                continue
            if self._looks_like_table_row(block) and len(block) <= 500:
                units.append(block)
                continue
            if len(block) <= 260:
                units.append(block)
                continue
            for sentence in re.split(r"(?<=[。！？；;])\s*|\n+", block):
                sentence = sentence.strip()
                if sentence:
                    units.append(sentence)
        return self._merge_short_units(units)

    def _merge_short_units(self, units: List[str]) -> List[str]:
        merged = []
        seen = set()
        buffer = ""
        for unit in units:
            if not buffer:
                buffer = unit
            elif len(buffer) < 80 and not self._looks_like_table_row(buffer):
                buffer = f"{buffer} {unit}".strip()
            else:
                key = _normalize(buffer)
                if key and key not in seen:
                    merged.append(buffer)
                    seen.add(key)
                buffer = unit
        if buffer:
            key = _normalize(buffer)
            if key and key not in seen:
                merged.append(buffer)
        return merged

    def _table_header(self, text: str) -> str:
        for line in text.splitlines():
            line = line.strip()
            if self._looks_like_table_row(line) and any(keyword in line for keyword in ["项目", "指标", "年份", "报告期"]):
                return line
        return ""

    def _looks_like_table_row(self, text: str) -> bool:
        return "|" in text or bool(re.search(r"\S\s{2,}\S", text))

    def _are_adjacent(self, left: Document, right: Document) -> bool:
        if _doc_identity(left) != _doc_identity(right):
            return False
        left_index = left.metadata.get("chunk_index")
        right_index = right.metadata.get("chunk_index")
        if isinstance(left_index, int) and isinstance(right_index, int) and abs(left_index - right_index) == 1:
            return True
        left_page = left.metadata.get("page_end") or left.metadata.get("page_start")
        right_page = right.metadata.get("page_start") or right.metadata.get("page_end")
        if left_page is None or right_page is None:
            return False
        try:
            return abs(int(right_page) - int(left_page)) <= 1
        except (TypeError, ValueError):
            return False

    def _merge_group(self, docs: List[Document]) -> Document:
        first = docs[0]
        content = "\n\n".join((doc.page_content or "").strip() for doc in docs if (doc.page_content or "").strip())
        metadata = dict(first.metadata)
        page_starts = [doc.metadata.get("page_start") for doc in docs if doc.metadata.get("page_start") is not None]
        page_ends = [doc.metadata.get("page_end") or doc.metadata.get("page_start") for doc in docs if (doc.metadata.get("page_end") or doc.metadata.get("page_start")) is not None]
        if page_starts:
            metadata["page_start"] = min(page_starts)
        if page_ends:
            metadata["page_end"] = max(page_ends)
        metadata["chunk_id"] = first.metadata.get("chunk_id")
        metadata["merged_chunk_ids"] = [doc.metadata.get("chunk_id") for doc in docs if doc.metadata.get("chunk_id")]
        metadata["context_assembly_action"] = "adjacent_merge"
        metadata["context_original_chunk_count"] = len(docs)
        return Document(page_content=content, metadata=metadata)

    def _copy_doc(self, doc: Document, content: str, **metadata_updates: Any) -> Document:
        metadata = dict(doc.metadata)
        metadata.update(metadata_updates)
        return Document(page_content=content, metadata=metadata)

    def _similarity(self, left: str, right: str) -> float:
        if not left or not right:
            return 0.0
        if left == right:
            return 1.0
        return SequenceMatcher(None, left, right).ratio()

    def _rank_score(self, doc: Document) -> float:
        for key in ["rerank_combined_score", "rerank_score", "combined_score", "rrf_score"]:
            value = doc.metadata.get(key)
            if isinstance(value, (int, float)):
                return float(value)
        return 0.0

    def _document_order_key(self, doc: Document) -> Tuple[str, int, int]:
        metadata = doc.metadata
        doc_id = str(_doc_identity(doc))
        page = metadata.get("page_start") or metadata.get("page_end") or 0
        chunk_index = metadata.get("chunk_index") or 0
        try:
            page = int(page)
        except (TypeError, ValueError):
            page = 0
        try:
            chunk_index = int(chunk_index)
        except (TypeError, ValueError):
            chunk_index = 0
        return doc_id, page, chunk_index

    def _debug(
        self,
        original_count: int,
        final_count: int,
        original_chars: int,
        final_chars: int,
        *,
        exact_dropped: int,
        near_dropped: int,
        noise_dropped: int,
        merged_count: int,
        compressed_count: int,
        truncated: bool,
    ) -> Dict[str, Any]:
        return {
            "enabled": self.config.enabled,
            "original_doc_count": original_count,
            "final_doc_count": final_count,
            "original_chars": original_chars,
            "final_chars": final_chars,
            "char_reduction_ratio": round(1 - final_chars / original_chars, 4) if original_chars else 0.0,
            "exact_dedup_dropped": exact_dropped,
            "near_dedup_dropped": near_dropped,
            "noise_filter_dropped": noise_dropped,
            "adjacent_merged": merged_count,
            "compressed_docs": compressed_count,
            "truncated": truncated,
            "top_n": self.config.top_n,
            "max_chars": self.config.max_chars,
        }


def _doc_identity(doc: Document) -> str:
    metadata = doc.metadata
    return str(metadata.get("doc_id") or metadata.get("file_name") or metadata.get("source") or "")


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", text or "").replace("％", "%")


def _tokens_from_query(query: str) -> List[str]:
    chinese_terms = re.findall(r"[\u4e00-\u9fffA-Za-z0-9.%％]{2,}", query or "")
    numbers = re.findall(r"(?:19|20)\d{2}|[-+]?\d[\d,，]*(?:\.\d+)?%?", query or "")
    return chinese_terms + numbers


def _dedupe(items: Iterable[str]) -> List[str]:
    seen = set()
    result = []
    for item in items:
        normalized = item.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        result.append(normalized)
    return result
