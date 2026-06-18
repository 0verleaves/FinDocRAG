import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.documents import Document

from .ingestion import clean_text, stable_hash


@dataclass
class ChunkQualityConfig:
    enabled: bool = True
    tiny_chars: int = 40
    short_chars: int = 100
    normal_chars: int = 1200
    long_chars: int = 2500
    split_target_chars: int = 1000
    split_overlap_chars: int = 150
    tiny_standalone_enabled: bool = False
    tiny_keep_if_financial: bool = False
    tiny_attach_to_neighbor: bool = True


@dataclass
class ChunkQualityStats:
    raw_chunk_count: int = 0
    final_chunk_count: int = 0
    boilerplate_dropped: int = 0
    tiny_chunks_seen: int = 0
    tiny_chunks_dropped: int = 0
    tiny_chunks_attached_to_metadata: int = 0
    tiny_chunks_merged_into_content: int = 0
    standalone_tiny_chunks: int = 0
    short_chunks_merged: int = 0
    title_chunks_merged: int = 0
    long_chunks_split: int = 0
    split_child_chunks: int = 0
    size_buckets: Dict[str, int] = field(default_factory=dict)
    quality_counts: Dict[str, int] = field(default_factory=dict)
    shortest_examples: List[Dict[str, Any]] = field(default_factory=list)
    longest_examples: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_chunk_count": self.raw_chunk_count,
            "final_chunk_count": self.final_chunk_count,
            "boilerplate_dropped": self.boilerplate_dropped,
            "tiny_chunks_seen": self.tiny_chunks_seen,
            "tiny_chunks_dropped": self.tiny_chunks_dropped,
            "tiny_chunks_attached_to_metadata": self.tiny_chunks_attached_to_metadata,
            "tiny_chunks_merged_into_content": self.tiny_chunks_merged_into_content,
            "standalone_tiny_chunks": self.standalone_tiny_chunks,
            "short_chunks_merged": self.short_chunks_merged,
            "title_chunks_merged": self.title_chunks_merged,
            "long_chunks_split": self.long_chunks_split,
            "split_child_chunks": self.split_child_chunks,
            "size_buckets": dict(self.size_buckets),
            "quality_counts": dict(self.quality_counts),
            "shortest_examples": list(self.shortest_examples),
            "longest_examples": list(self.longest_examples),
        }


class ChunkQualityProcessor:
    """Apply conservative index-time cleanup to Docling chunks."""

    BOILERPLATE_PATTERNS = [
        r"免责声明",
        r"重要声明",
        r"法律声明",
        r"分析师声明",
        r"评级说明",
        r"风险提示及免责条款",
        r"本报告仅供",
        r"联系人",
        r"联系电话",
        r"电子邮件",
        r"邮箱",
        r"report[@＠]wind",
        r"www\.",
        r"^\s*\d+\s*/\s*\d+\s*$",
        r"京公[网網]安备",
        r"ICP备",
        r"^\s*[-—_=]{3,}\s*$",
        r"^\s*无。?\s*$",
        r"^[□☑☒√✓\s]*(?:适用|不适用|是|否)(?:\s*[□☑☒√✓]\s*(?:适用|不适用|是|否))*\s*$",
    ]
    DOT_LEADER_RE = re.compile(r"\.{4,}|…{2,}|·{4,}")
    SOURCE_NOTE_RE = re.compile(r"^(?:资料|数据|信息)?来源[：:]", re.IGNORECASE)
    YEAR_RE = re.compile(r"(19|20)\d{2}\s*年?")
    NUMBER_RE = re.compile(r"[-+]?\d+(?:\.\d+)?\s*(?:%|％|万元|亿元|元|股|吨|GWh|MW|kW)?")
    TABLE_RE = re.compile(r"(^|\n)\s*\|.+\|\s*(\n|$)")
    FINANCIAL_TERMS = [
        "营收",
        "收入",
        "营业收入",
        "净利润",
        "毛利率",
        "毛利",
        "成本",
        "费用",
        "资产",
        "负债",
        "现金流",
        "应收",
        "存货",
        "同比",
        "增长",
        "下降",
        "利润",
        "主营业务",
        "研发",
        "偿债",
        "流动比率",
        "每股收益",
        "报告期",
    ]

    def __init__(self, config: Optional[ChunkQualityConfig] = None):
        self.config = config or ChunkQualityConfig()
        self.stats = ChunkQualityStats()
        self._boilerplate_res = [re.compile(pattern, re.IGNORECASE) for pattern in self.BOILERPLATE_PATTERNS]

    def process(self, chunks: List[Document]) -> Tuple[List[Document], ChunkQualityStats]:
        self.stats = ChunkQualityStats(raw_chunk_count=len(chunks))
        annotated = [self._annotate(doc) for doc in chunks]
        self.stats.tiny_chunks_seen = sum(
            1 for doc in annotated
            if doc.metadata.get("chunk_size_bucket") == "tiny"
        )
        if not self.config.enabled:
            self._finalize_examples(annotated)
            self.stats.final_chunk_count = len(annotated)
            return annotated, self.stats

        filtered = []
        for doc in annotated:
            metadata = doc.metadata
            if metadata.get("is_boilerplate") and not metadata.get("has_financial_evidence"):
                self.stats.boilerplate_dropped += 1
                if metadata.get("chunk_size_bucket") == "tiny":
                    self.stats.tiny_chunks_dropped += 1
                continue
            filtered.append(doc)

        filtered = self._remove_standalone_tiny(filtered)
        merged = self._merge_short_neighbors(filtered)
        split = []
        for doc in merged:
            if doc.metadata.get("chunk_size", len(doc.page_content)) > self.config.long_chars:
                children = self._split_long_chunk(doc)
                if len(children) > 1:
                    self.stats.long_chunks_split += 1
                    self.stats.split_child_chunks += len(children)
                    split.extend(children)
                    continue
            split.append(doc)

        split = self._remove_standalone_tiny(split)
        final_docs = [self._annotate(doc) for doc in split]
        self.stats.final_chunk_count = len(final_docs)
        self._finalize_examples(final_docs)
        return final_docs, self.stats

    def _annotate(self, doc: Document) -> Document:
        text = clean_text(doc.page_content or "")
        metadata = dict(doc.metadata)
        metadata["chunk_size"] = len(text)
        metadata["chunk_size_bucket"] = self._size_bucket(len(text))
        metadata["has_financial_evidence"] = self._has_financial_evidence(text)
        metadata["is_table_like"] = self._is_table_like(text, metadata)
        metadata["is_boilerplate"] = self._is_boilerplate(text)
        quality, reason = self._quality_label(text, metadata)
        metadata["chunk_quality"] = quality
        metadata["chunk_quality_reason"] = reason
        return Document(page_content=text, metadata=metadata)

    def _size_bucket(self, size: int) -> str:
        if size < self.config.tiny_chars:
            return "tiny"
        if size < self.config.short_chars:
            return "short"
        if size <= self.config.normal_chars:
            return "normal"
        if size <= self.config.long_chars:
            return "medium"
        return "long"

    def _has_financial_evidence(self, text: str) -> bool:
        if not text:
            return False
        has_number = bool(self.NUMBER_RE.search(text))
        has_year = bool(self.YEAR_RE.search(text))
        has_term = any(term in text for term in self.FINANCIAL_TERMS)
        return (has_number and (has_year or has_term)) or (has_year and has_term)

    def _is_table_like(self, text: str, metadata: Dict[str, Any]) -> bool:
        labels = [str(label).lower() for label in metadata.get("doc_item_labels") or []]
        if any("table" in label or "表" in label for label in labels):
            return True
        if self.TABLE_RE.search(text):
            return True
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        numeric_lines = sum(1 for line in lines if len(self.NUMBER_RE.findall(line)) >= 2)
        return len(lines) >= 3 and numeric_lines >= 2

    def _is_boilerplate(self, text: str) -> bool:
        compact = text.strip()
        if not compact:
            return True
        if any(pattern.search(compact) for pattern in self._boilerplate_res):
            return True
        if self.DOT_LEADER_RE.search(compact) and len(compact) < 160:
            return True
        return False

    def _is_source_note(self, doc: Document) -> bool:
        return bool(self.SOURCE_NOTE_RE.search((doc.page_content or "").strip()))

    def _quality_label(self, text: str, metadata: Dict[str, Any]) -> Tuple[str, str]:
        if metadata.get("is_boilerplate"):
            return "boilerplate", "matched_boilerplate_pattern"
        if metadata.get("chunk_size_bucket") in {"tiny", "short"}:
            if metadata.get("has_financial_evidence"):
                return "short_financial", "short_but_contains_financial_evidence"
            if self._is_title_like(Document(page_content=text, metadata=metadata)):
                return "title_like", "short_title_or_heading"
            return "short_weak", "short_without_financial_evidence"
        if metadata.get("chunk_size_bucket") == "long":
            return "long", "longer_than_configured_threshold"
        if metadata.get("is_table_like"):
            return "table_like", "table_or_multi_number_lines"
        return "normal", "default"

    def _is_title_like(self, doc: Document) -> bool:
        text = (doc.page_content or "").strip()
        if not text or len(text) >= self.config.short_chars:
            return False
        if "\n" in text:
            return False
        if doc.metadata.get("headings") and text in doc.metadata.get("headings"):
            return True
        if len(text) < self.config.tiny_chars and re.search(r"(报告|研究|公告|说明书|招股书|年报)$", text):
            return True
        return bool(re.match(r"^(第[一二三四五六七八九十0-9]+[章节部分]|[一二三四五六七八九十0-9]+[、.．])", text))

    def _remove_standalone_tiny(self, docs: List[Document]) -> List[Document]:
        if self.config.tiny_standalone_enabled:
            return docs

        result: List[Document] = []
        pending_tiny: List[Document] = []

        for doc in docs:
            if self._is_tiny_doc(doc):
                pending_tiny.append(doc)
                continue

            if pending_tiny:
                doc = self._attach_tiny_chunks(doc, pending_tiny)
                pending_tiny = []
            result.append(doc)

        if pending_tiny:
            if self.config.tiny_attach_to_neighbor and result:
                result[-1] = self._attach_tiny_chunks(result[-1], pending_tiny, attach_after=True)
            else:
                self.stats.tiny_chunks_dropped += len(pending_tiny)

        return result

    def _is_tiny_doc(self, doc: Document) -> bool:
        return len(clean_text(doc.page_content or "")) < self.config.tiny_chars

    def _attach_tiny_chunks(
        self,
        doc: Document,
        tiny_chunks: Sequence[Document],
        attach_after: bool = False,
    ) -> Document:
        metadata = dict(doc.metadata)
        text = doc.page_content or ""
        attached_records = list(metadata.get("attached_tiny_chunks") or [])
        source_notes = list(metadata.get("attached_source_notes") or [])
        financial_texts = list(metadata.get("attached_tiny_financial_texts") or [])
        title_chunks: List[Document] = []
        content_chunks: List[Document] = []

        for tiny in tiny_chunks:
            tiny_text = clean_text(tiny.page_content or "")
            if not tiny_text:
                self.stats.tiny_chunks_dropped += 1
                continue

            record = {
                "chunk_id": tiny.metadata.get("chunk_id"),
                "text": tiny_text,
                "page_start": tiny.metadata.get("page_start"),
                "page_end": tiny.metadata.get("page_end"),
                "reason": self._tiny_attachment_reason(tiny),
            }
            attached_records.append(record)

            if self._is_title_like(tiny):
                title_chunks.append(tiny)
                self.stats.title_chunks_merged += 1
                self.stats.tiny_chunks_attached_to_metadata += 1
                continue

            if self._is_source_note(tiny):
                if tiny_text not in source_notes:
                    source_notes.append(tiny_text)
                self.stats.tiny_chunks_attached_to_metadata += 1
                continue

            if tiny.metadata.get("has_financial_evidence") and not self.config.tiny_keep_if_financial:
                financial_texts.append(tiny_text)
                content_chunks.append(tiny)
                self.stats.tiny_chunks_merged_into_content += 1
                continue

            self.stats.tiny_chunks_attached_to_metadata += 1

        if title_chunks:
            metadata = self._metadata_with_titles(metadata, title_chunks)
        if attached_records:
            metadata["attached_tiny_chunks"] = attached_records
        if source_notes:
            metadata["attached_source_notes"] = source_notes
        if financial_texts:
            metadata["attached_tiny_financial_texts"] = financial_texts
        if tiny_chunks:
            metadata["original_chunk_count"] = metadata.get("original_chunk_count", 1) + len(tiny_chunks)
            metadata["page_start"] = self._min_present(
                [metadata.get("page_start")] + [tiny.metadata.get("page_start") for tiny in tiny_chunks]
            )
            metadata["page_end"] = self._max_present(
                [metadata.get("page_end")] + [tiny.metadata.get("page_end") for tiny in tiny_chunks]
            )

        if content_chunks:
            tiny_text = "\n".join(tiny.page_content for tiny in content_chunks if tiny.page_content)
            text = clean_text(f"{text}\n{tiny_text}" if attach_after else f"{tiny_text}\n{text}")
            return self._refresh_identity(Document(page_content=text, metadata=metadata))

        return Document(page_content=text, metadata=metadata)

    def _tiny_attachment_reason(self, doc: Document) -> str:
        if self._is_title_like(doc):
            return "title_like"
        if self._is_source_note(doc):
            return "source_note"
        if doc.metadata.get("has_financial_evidence"):
            return "financial_evidence"
        return "metadata_only"

    def _metadata_with_titles(self, metadata: Dict[str, Any], titles: Sequence[Document]) -> Dict[str, Any]:
        metadata = dict(metadata)
        title_texts = [title.page_content.strip() for title in titles if title.page_content.strip()]
        headings = list(metadata.get("headings") or [])
        for title in title_texts:
            if title not in headings:
                headings.append(title)
        metadata["headings"] = headings
        metadata["merged_title_chunks"] = [
            title.metadata.get("chunk_id") for title in titles if title.metadata.get("chunk_id")
        ]
        return metadata

    def _attach_titles(self, doc: Document, titles: Sequence[Document]) -> Document:
        metadata = self._metadata_with_titles(doc.metadata, titles)
        metadata["original_chunk_count"] = metadata.get("original_chunk_count", 1) + len(titles)
        return Document(page_content=doc.page_content, metadata=metadata)

    def _merge_short_neighbors(self, docs: List[Document]) -> List[Document]:
        merged: List[Document] = []
        index = 0
        while index < len(docs):
            current = docs[index]
            if self._should_merge_with_next(current, docs, index):
                next_doc = docs[index + 1]
                merged_doc = self._merge_docs([current, next_doc])
                merged.append(merged_doc)
                self.stats.short_chunks_merged += 1
                index += 2
                continue
            merged.append(current)
            index += 1
        return merged

    def _should_merge_with_next(self, current: Document, docs: List[Document], index: int) -> bool:
        if index + 1 >= len(docs):
            return False
        if current.metadata.get("chunk_size_bucket") not in {"tiny", "short"}:
            return False
        if current.metadata.get("has_financial_evidence"):
            return False
        if current.metadata.get("is_boilerplate"):
            return False
        next_doc = docs[index + 1]
        return (
            current.metadata.get("doc_id") == next_doc.metadata.get("doc_id")
            and self._pages_are_adjacent(current.metadata, next_doc.metadata)
            and self._headings_compatible(current.metadata, next_doc.metadata)
        )

    def _merge_docs(self, docs: Sequence[Document]) -> Document:
        first = docs[0]
        text = clean_text("\n\n".join(doc.page_content for doc in docs if doc.page_content))
        metadata = dict(first.metadata)
        metadata["merged_from_chunk_ids"] = [
            doc.metadata.get("chunk_id") for doc in docs if doc.metadata.get("chunk_id")
        ]
        metadata["original_chunk_count"] = sum(doc.metadata.get("original_chunk_count", 1) for doc in docs)
        metadata["page_start"] = self._min_present(doc.metadata.get("page_start") for doc in docs)
        metadata["page_end"] = self._max_present(doc.metadata.get("page_end") for doc in docs)
        metadata["headings"] = self._merge_list_metadata(docs, "headings")
        metadata["doc_item_labels"] = self._merge_list_metadata(docs, "doc_item_labels")
        return self._refresh_identity(Document(page_content=text, metadata=metadata))

    def _split_long_chunk(self, doc: Document) -> List[Document]:
        units = self._split_units(doc.page_content)
        if not units or len(units) <= 1:
            return [doc]

        parts = self._pack_units(units, doc.metadata.get("is_table_like"))
        if len(parts) <= 1:
            return [doc]

        parent_chunk_id = doc.metadata.get("chunk_id")
        children = []
        for index, part in enumerate(parts):
            metadata = dict(doc.metadata)
            metadata["parent_chunk_id"] = parent_chunk_id
            metadata["is_split_from_long_chunk"] = True
            metadata["sub_chunk_index"] = index
            metadata["original_chunk_size"] = doc.metadata.get("chunk_size", len(doc.page_content))
            table_header = self._table_header(doc.page_content) if doc.metadata.get("is_table_like") else ""
            if table_header:
                metadata["table_header"] = table_header
            child = Document(page_content=part, metadata=metadata)
            children.append(self._refresh_identity(child, sub_chunk_index=index, parent_chunk_id=parent_chunk_id))
        return children

    def _split_units(self, text: str) -> List[str]:
        lines = [line.rstrip() for line in text.splitlines()]
        units = []
        buffer: List[str] = []
        for line in lines:
            if line.strip():
                buffer.append(line)
                continue
            if buffer:
                units.append("\n".join(buffer).strip())
                buffer = []
        if buffer:
            units.append("\n".join(buffer).strip())

        if len(units) <= 1:
            units = [unit.strip() for unit in re.split(r"(?<=[。！？；;])\s*", text) if unit.strip()]
        return units

    def _pack_units(self, units: Sequence[str], table_like: bool) -> List[str]:
        parts: List[str] = []
        current: List[str] = []
        current_len = 0
        header = self._table_header("\n".join(units)) if table_like else ""

        for unit in units:
            separator = "\n" if current else ""
            projected = current_len + len(separator) + len(unit)
            if current and projected > self.config.split_target_chars:
                parts.append(self._with_overlap(current, header, parts))
                overlap = self._overlap_text(parts[-1])
                current = [overlap, unit] if overlap else [unit]
                current_len = sum(len(item) for item in current) + max(len(current) - 1, 0)
                continue
            current.append(unit)
            current_len = projected

        if current:
            parts.append(self._with_overlap(current, header, parts))
        return [part for part in parts if part.strip()]

    def _with_overlap(self, units: Sequence[str], header: str, existing_parts: Sequence[str]) -> str:
        text = clean_text("\n".join(unit for unit in units if unit))
        if header and existing_parts and not text.startswith(header):
            text = clean_text(f"{header}\n{text}")
        return text

    def _overlap_text(self, text: str) -> str:
        if self.config.split_overlap_chars <= 0:
            return ""
        overlap = text[-self.config.split_overlap_chars:].strip()
        if "\n" in overlap:
            overlap = overlap.split("\n", 1)[-1].strip()
        return overlap

    def _table_header(self, text: str) -> str:
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if "|" in stripped or any(term in stripped for term in ["项目", "指标", "金额", "比例", "年份"]):
                return stripped[:240]
        return ""

    def _refresh_identity(
        self,
        doc: Document,
        sub_chunk_index: Optional[int] = None,
        parent_chunk_id: Optional[str] = None,
    ) -> Document:
        text = clean_text(doc.page_content or "")
        metadata = dict(doc.metadata)
        content_hash = stable_hash(text, length=24)
        doc_id = metadata.get("doc_id", "")
        if parent_chunk_id is not None:
            chunk_id = stable_hash(f"{doc_id}:{parent_chunk_id}:{sub_chunk_index}:{content_hash}", length=24)
        elif metadata.get("merged_from_chunk_ids"):
            merged_key = ":".join(str(item) for item in metadata.get("merged_from_chunk_ids") or [])
            chunk_id = stable_hash(f"{doc_id}:merged:{merged_key}:{content_hash}", length=24)
        else:
            chunk_id = metadata.get("chunk_id") or stable_hash(f"{doc_id}:{content_hash}", length=24)
        metadata["chunk_id"] = chunk_id
        metadata["content_hash"] = content_hash
        metadata["chunk_size"] = len(text)
        return Document(page_content=text, metadata=metadata)

    def _pages_are_adjacent(self, left: Dict[str, Any], right: Dict[str, Any]) -> bool:
        left_end = left.get("page_end") or left.get("page_start")
        right_start = right.get("page_start") or right.get("page_end")
        if left_end is None or right_start is None:
            return True
        return int(right_start) - int(left_end) <= 1

    def _headings_compatible(self, left: Dict[str, Any], right: Dict[str, Any]) -> bool:
        left_headings = left.get("headings") or []
        right_headings = right.get("headings") or []
        if not left_headings or not right_headings:
            return True
        return left_headings[-1] == right_headings[-1]

    def _merge_list_metadata(self, docs: Sequence[Document], key: str) -> List[Any]:
        values = []
        for doc in docs:
            for value in doc.metadata.get(key) or []:
                if value not in values:
                    values.append(value)
        return values

    def _min_present(self, values: Sequence[Any]) -> Optional[Any]:
        present = [value for value in values if value is not None]
        return min(present) if present else None

    def _max_present(self, values: Sequence[Any]) -> Optional[Any]:
        present = [value for value in values if value is not None]
        return max(present) if present else None

    def _finalize_examples(self, docs: List[Document]) -> None:
        self.stats.size_buckets = {}
        self.stats.quality_counts = {}
        self.stats.standalone_tiny_chunks = 0
        for doc in docs:
            bucket = doc.metadata.get("chunk_size_bucket", "unknown")
            quality = doc.metadata.get("chunk_quality", "unknown")
            self.stats.size_buckets[bucket] = self.stats.size_buckets.get(bucket, 0) + 1
            self.stats.quality_counts[quality] = self.stats.quality_counts.get(quality, 0) + 1
            if bucket == "tiny":
                self.stats.standalone_tiny_chunks += 1

        sorted_docs = sorted(docs, key=lambda item: item.metadata.get("chunk_size", len(item.page_content)))
        self.stats.shortest_examples = [self._example(doc) for doc in sorted_docs[:20]]
        self.stats.longest_examples = [self._example(doc) for doc in reversed(sorted_docs[-20:])]

    def _example(self, doc: Document) -> Dict[str, Any]:
        text = " ".join((doc.page_content or "").split())
        return {
            "file_name": doc.metadata.get("file_name"),
            "page_start": doc.metadata.get("page_start"),
            "page_end": doc.metadata.get("page_end"),
            "chunk_id": doc.metadata.get("chunk_id"),
            "chunk_size": doc.metadata.get("chunk_size", len(doc.page_content)),
            "chunk_quality": doc.metadata.get("chunk_quality"),
            "chunk_quality_reason": doc.metadata.get("chunk_quality_reason"),
            "chunk_size_bucket": doc.metadata.get("chunk_size_bucket"),
            "preview": text[:220],
        }
