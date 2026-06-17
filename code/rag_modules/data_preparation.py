import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from langchain_core.documents import Document
from transformers import AutoTokenizer

from .chunk_quality import ChunkQualityConfig, ChunkQualityProcessor, ChunkQualityStats
from .ingestion import (
    build_parser_options,
    classify_document,
    clean_text,
    create_docling_converter,
    load_docling_document,
    stable_hash,
    write_ingestion_reports,
)
from .ingestion.utils import file_sha256


logger = logging.getLogger(__name__)


class DataPreparationModule:
    """Load PDFs with Docling and create retrieval chunks."""

    SUPPORTED_EXTENSIONS = {".pdf"}
    CHUNK_STRATEGY = "docling_hybrid_quality_v2"

    def __init__(
        self,
        data_path: str,
        limit: Optional[int] = None,
        offset: int = 0,
        file_filter: Optional[str] = None,
        parser_mode: str = "docling_no_ocr",
        docling_do_table_structure: bool = True,
        docling_batch_size: int = 1,
        docling_queue_max_size: int = 8,
        docling_cache_enabled: bool = True,
        docling_cache_path: Optional[str] = None,
        chunk_tokenizer_model: str = "BAAI/bge-m3",
        chunk_max_tokens: int = 1024,
        chunk_quality_config: Optional[ChunkQualityConfig] = None,
        parent_context_enabled: bool = True,
        parent_context_strategy: str = "local_window_v1",
        parent_context_window_chunks: int = 1,
        parent_context_same_heading_only: bool = False,
        parent_context_page_window: int = 1,
        parent_context_max_chars_per_hit: int = 1800,
    ):
        self.data_path = Path(data_path).resolve()
        self.limit = limit
        self.offset = offset
        self.file_filter = file_filter
        self.parser_mode = parser_mode
        self.docling_do_table_structure = docling_do_table_structure
        self.docling_batch_size = docling_batch_size
        self.docling_queue_max_size = docling_queue_max_size
        self.docling_cache_enabled = docling_cache_enabled
        self.docling_cache_path = Path(docling_cache_path).resolve() if docling_cache_path else None
        self.chunk_tokenizer_model = chunk_tokenizer_model
        self.chunk_max_tokens = chunk_max_tokens
        self.chunk_quality_config = chunk_quality_config or ChunkQualityConfig()
        self.chunk_quality_stats = ChunkQualityStats()
        self.parent_context_enabled = parent_context_enabled
        self.parent_context_strategy = parent_context_strategy
        self.parent_context_window_chunks = parent_context_window_chunks
        self.parent_context_same_heading_only = parent_context_same_heading_only
        self.parent_context_page_window = parent_context_page_window
        self.parent_context_max_chars_per_hit = parent_context_max_chars_per_hit
        self.documents: List[Document] = []
        self.chunks: List[Document] = []
        self.parent_child_map: Dict[str, str] = {}
        self.last_parent_context_debug: Dict[str, Any] = {}
        self.document_records: List[Dict[str, Any]] = []
        self.failed_documents: List[Dict[str, Any]] = []
        self.selected_files: List[str] = []
        self.total_candidate_files = 0
        self.build_scope = "full"
        self.source_records: List[Dict[str, Any]] = []
        self.parser_options: Dict[str, Any] = self._build_parser_options()
        self._converter: Optional[DocumentConverter] = None
        self._chunker: Optional[HybridChunker] = None

    def scan_sources(self) -> Dict[str, Any]:
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data path does not exist: {self.data_path}")

        self.source_records = []
        selected_files = self._discover_pdf_files()
        for pdf_file in selected_files:
            relative_path = pdf_file.relative_to(self.data_path).as_posix()
            file_hash = file_sha256(pdf_file)
            self.source_records.append({
                "doc_id": stable_hash(f"{relative_path}:{file_hash}", length=24),
                "source": str(pdf_file),
                "relative_path": relative_path,
                "file_name": pdf_file.name,
                "file_ext": pdf_file.suffix.lower(),
                "file_size": pdf_file.stat().st_size,
                "file_hash": file_hash,
                "source_channel": "local_file",
            })

        return {
            "file_hashes": {
                record["relative_path"]: record["file_hash"]
                for record in sorted(self.source_records, key=lambda item: item["relative_path"])
            },
            "selected_files": self.selected_files,
            "processed_files": sorted(record["relative_path"] for record in self.source_records),
            "total_candidate_files": self.total_candidate_files,
            "build_scope": self.build_scope,
            "document_count": len(self.source_records),
            "parser_mode": self.parser_mode,
            "parser_options": self.parser_options,
        }

    def load_documents(self, cached_chunks: Optional[Dict[str, List[Document]]] = None) -> List[Document]:
        logger.info("Loading PDF documents from %s with Docling", self.data_path)
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data path does not exist: {self.data_path}")

        self.documents = []
        self.chunks = []
        self.parent_child_map = {}
        self.document_records = []
        self.failed_documents = []
        self.selected_files = []
        self.total_candidate_files = 0
        self.build_scope = "full"
        self.source_records = []
        self.parser_options = self._build_parser_options()
        self._converter = None
        self._chunker = self._create_chunker()
        self.chunk_quality_stats = ChunkQualityStats()

        pdf_files = self._discover_pdf_files()
        for pdf_file in pdf_files:
            relative_path = pdf_file.relative_to(self.data_path).as_posix()
            reusable_chunks = (cached_chunks or {}).get(relative_path)
            if reusable_chunks and self._can_reuse_cached_file(pdf_file, reusable_chunks):
                self._load_cached_pdf_file(pdf_file, reusable_chunks)
            else:
                self._load_pdf_file(pdf_file)

        logger.info(
            "Loaded %s parsed documents from %s PDF files",
            len(self.documents),
            len(self.document_records),
        )
        return self.documents

    def chunk_documents(self) -> List[Document]:
        if not self.document_records:
            raise ValueError("Please load documents before chunking.")

        logger.info("Using %s precomputed Docling hybrid chunks", len(self.chunks))
        return self.chunks

    def load_cached_chunks(self, chunks: List[Document], source_signature: Dict[str, Any]) -> None:
        self.documents = []
        self.chunks = chunks
        self.chunk_quality_stats = ChunkQualityStats()
        self.parent_child_map = {
            chunk.metadata.get("chunk_id"): chunk.metadata.get("doc_id")
            for chunk in chunks
            if chunk.metadata.get("chunk_id")
        }
        self.failed_documents = []
        self.selected_files = source_signature.get("selected_files", [])
        self.total_candidate_files = source_signature.get("total_candidate_files", 0)
        self.build_scope = source_signature.get("build_scope", "unknown")
        self.document_records = self._document_records_from_chunks(chunks)

    def get_statistics(self) -> Dict[str, Any]:
        total_pages = sum(record.get("page_count", 0) for record in self.document_records)
        total_characters = sum(record.get("char_count", 0) for record in self.document_records)
        empty_pages = sum(record.get("empty_pages", 0) for record in self.document_records)
        chunk_sizes = [chunk.metadata.get("chunk_size", len(chunk.page_content)) for chunk in self.chunks]
        quality_stats = self._chunk_quality_statistics()

        doc_types: Dict[str, int] = {}
        chunks_by_doc_type: Dict[str, int] = {}
        for record in self.document_records:
            doc_type = record.get("doc_type", "unknown")
            doc_types[doc_type] = doc_types.get(doc_type, 0) + 1

        for chunk in self.chunks:
            doc_type = chunk.metadata.get("doc_type", "unknown")
            chunks_by_doc_type[doc_type] = chunks_by_doc_type.get(doc_type, 0) + 1

        warning_count = sum(len(record.get("parser_warnings", [])) for record in self.document_records)
        suspect_documents = sum(1 for record in self.document_records if record.get("has_parser_warnings"))
        docling_cache_hits = sum(1 for record in self.document_records if record.get("docling_cache_hit") is True)
        docling_cache_misses = sum(1 for record in self.document_records if record.get("docling_cache_hit") is False)
        required_metadata = {"chunk_id", "doc_id", "source", "doc_type", "content_hash"}
        chunks_missing_required_metadata = sum(
            1
            for chunk in self.chunks
            if any(key not in chunk.metadata or chunk.metadata.get(key) in (None, "") for key in required_metadata)
        )

        return {
            "total_files": len(self.document_records),
            "total_candidate_files": self.total_candidate_files,
            "selected_files": self.selected_files,
            "build_scope": self.build_scope,
            "total_documents": len(self.documents) if self.documents else len(self.document_records),
            "total_pages": total_pages,
            "total_chunks": len(self.chunks),
            "total_characters": total_characters,
            "failed_documents": len(self.failed_documents),
            "parser_mode": self.parser_mode,
            "parser_options": self.parser_options,
            "docling_cache_enabled": self.docling_cache_enabled,
            "docling_cache_hits": docling_cache_hits,
            "docling_cache_misses": docling_cache_misses,
            "docling_cache_hit_rate": (
                docling_cache_hits / (docling_cache_hits + docling_cache_misses)
                if docling_cache_hits + docling_cache_misses else 0
            ),
            "warning_count": warning_count,
            "suspect_documents": suspect_documents,
            "empty_pages": empty_pages,
            "empty_page_ratio": empty_pages / total_pages if total_pages else 0,
            "avg_chars_per_page": total_characters / total_pages if total_pages else 0,
            "avg_chunk_size": sum(chunk_sizes) / len(chunk_sizes) if chunk_sizes else 0,
            "short_chunks": sum(1 for size in chunk_sizes if size < 100),
            "long_chunks": sum(1 for size in chunk_sizes if size > 2500),
            "chunk_size_buckets": quality_stats.get("size_buckets", {}),
            "chunk_quality_counts": quality_stats.get("quality_counts", {}),
            "chunk_quality_raw_chunk_count": quality_stats.get("raw_chunk_count", 0),
            "chunk_quality_final_chunk_count": quality_stats.get("final_chunk_count", 0),
            "chunk_quality_boilerplate_dropped": quality_stats.get("boilerplate_dropped", 0),
            "chunk_quality_short_chunks_merged": quality_stats.get("short_chunks_merged", 0),
            "chunk_quality_title_chunks_merged": quality_stats.get("title_chunks_merged", 0),
            "chunk_quality_long_chunks_split": quality_stats.get("long_chunks_split", 0),
            "chunk_quality_split_child_chunks": quality_stats.get("split_child_chunks", 0),
            "shortest_chunk_examples": quality_stats.get("shortest_examples", []),
            "longest_chunk_examples": quality_stats.get("longest_examples", []),
            "chunks_missing_required_metadata": chunks_missing_required_metadata,
            "doc_types": doc_types,
            "chunks_by_doc_type": chunks_by_doc_type,
        }

    def export_metadata(self, output_path: str):
        import json

        metadata_list = [
            {
                "source": doc.metadata.get("source"),
                "relative_path": doc.metadata.get("relative_path"),
                "file_name": doc.metadata.get("file_name"),
                "doc_id": doc.metadata.get("doc_id"),
                "doc_type": doc.metadata.get("doc_type"),
                "page_count": doc.metadata.get("page_count"),
                "parser_name": doc.metadata.get("parser_name"),
                "content_length": len(doc.page_content),
            }
            for doc in self.documents
        ]

        Path(output_path).write_text(
            json.dumps(metadata_list, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        logger.info("Exported metadata to %s", output_path)

    def export_ingestion_report(self, output_dir: str):
        return write_ingestion_reports(
            Path(output_dir),
            self.get_statistics(),
            self.document_records,
            self.failed_documents,
        )

    def get_parent_documents(self, child_chunks: List[Document]) -> List[Document]:
        if not self.parent_context_enabled:
            docs = self._dedupe_documents(child_chunks)
            self.last_parent_context_debug = self._parent_context_debug(
                raw_count=len(child_chunks),
                expanded_docs=docs,
                expanded_chunk_count=len(docs),
                deduped_count=len(child_chunks) - len(docs),
            )
            return docs

        chunks_by_doc = self._chunks_by_doc_id()
        expanded_docs: List[Document] = []
        expanded_chunk_ids = set()
        missing_hits = 0

        for child in child_chunks:
            child_id = child.metadata.get("chunk_id")
            doc_chunks = chunks_by_doc.get(child.metadata.get("doc_id"), [])
            child_position = self._find_chunk_position(doc_chunks, child_id)
            if child_position is None:
                missing_hits += 1
                expanded_docs.append(child)
                if child_id:
                    expanded_chunk_ids.add(child_id)
                continue

            selected_chunks = self._select_parent_window(doc_chunks, child_position)
            for selected in selected_chunks:
                chunk_id = selected.metadata.get("chunk_id")
                if chunk_id:
                    expanded_chunk_ids.add(chunk_id)
            expanded_docs.append(self._build_parent_context_doc(child, selected_chunks))

        deduped_docs = self._dedupe_documents(expanded_docs)
        self.last_parent_context_debug = self._parent_context_debug(
            raw_count=len(child_chunks),
            expanded_docs=deduped_docs,
            expanded_chunk_count=len(expanded_chunk_ids),
            deduped_count=len(expanded_docs) - len(deduped_docs),
            missing_hits=missing_hits,
        )
        return deduped_docs

    def _dedupe_documents(self, docs: List[Document]) -> List[Document]:
        seen = set()
        deduped: List[Document] = []
        for chunk in docs:
            key = (
                chunk.metadata.get("parent_context_id")
                or chunk.metadata.get("chunk_id")
                or chunk.metadata.get("content_hash")
                or chunk.page_content
            )
            if key in seen:
                continue
            seen.add(key)
            deduped.append(chunk)
        return deduped

    def _chunks_by_doc_id(self) -> Dict[str, List[Document]]:
        by_doc: Dict[str, List[Document]] = {}
        for chunk in self.chunks:
            doc_id = chunk.metadata.get("doc_id")
            if not doc_id:
                continue
            by_doc.setdefault(doc_id, []).append(chunk)
        for doc_id, chunks in by_doc.items():
            by_doc[doc_id] = sorted(
                chunks,
                key=lambda item: (
                    item.metadata.get("chunk_index") if item.metadata.get("chunk_index") is not None else 10**9,
                    item.metadata.get("page_start") if item.metadata.get("page_start") is not None else 10**9,
                    item.metadata.get("chunk_id") or "",
                ),
            )
        return by_doc

    def _find_chunk_position(self, doc_chunks: List[Document], chunk_id: Optional[str]) -> Optional[int]:
        if not chunk_id:
            return None
        for index, chunk in enumerate(doc_chunks):
            if chunk.metadata.get("chunk_id") == chunk_id:
                return index
        return None

    def _select_parent_window(self, doc_chunks: List[Document], child_position: int) -> List[Document]:
        child = doc_chunks[child_position]
        candidates = []
        for index, candidate in enumerate(doc_chunks):
            if self._is_parent_context_candidate(child, candidate, child_position, index):
                candidates.append((index, candidate))

        ordered_for_budget = sorted(
            candidates,
            key=lambda item: (
                0 if item[0] == child_position else 1,
                abs(item[0] - child_position),
                item[0],
            ),
        )
        selected = []
        selected_chars = 0
        child_id = child.metadata.get("chunk_id")
        for _, candidate in ordered_for_budget:
            content_len = len(candidate.page_content or "")
            candidate_id = candidate.metadata.get("chunk_id")
            if (
                selected
                and self.parent_context_max_chars_per_hit > 0
                and selected_chars + content_len > self.parent_context_max_chars_per_hit
                and candidate_id != child_id
            ):
                continue
            selected.append(candidate)
            selected_chars += content_len

        return sorted(selected, key=lambda item: item.metadata.get("chunk_index", 10**9))

    def _is_parent_context_candidate(
        self,
        child: Document,
        candidate: Document,
        child_position: int,
        candidate_position: int,
    ) -> bool:
        if child.metadata.get("chunk_id") == candidate.metadata.get("chunk_id"):
            return True
        same_parent_chunk = (
            child.metadata.get("parent_chunk_id")
            and child.metadata.get("parent_chunk_id") == candidate.metadata.get("parent_chunk_id")
        )
        chunk_close = abs(candidate_position - child_position) <= max(self.parent_context_window_chunks, 0)
        page_close = self._pages_within_window(child.metadata, candidate.metadata)
        heading_ok = (
            self._headings_compatible(child.metadata, candidate.metadata)
            if self.parent_context_same_heading_only
            else True
        )
        return heading_ok and (same_parent_chunk or chunk_close or page_close)

    def _pages_within_window(self, child: Dict[str, Any], candidate: Dict[str, Any]) -> bool:
        if self.parent_context_page_window < 0:
            return False
        child_start = child.get("page_start")
        child_end = child.get("page_end") or child_start
        candidate_start = candidate.get("page_start")
        candidate_end = candidate.get("page_end") or candidate_start
        if child_start is None or child_end is None or candidate_start is None or candidate_end is None:
            return False
        return (
            int(candidate_start) <= int(child_end) + self.parent_context_page_window
            and int(candidate_end) >= int(child_start) - self.parent_context_page_window
        )

    def _headings_compatible(self, left: Dict[str, Any], right: Dict[str, Any]) -> bool:
        left_headings = left.get("headings") or []
        right_headings = right.get("headings") or []
        if not left_headings or not right_headings:
            return True
        return list(left_headings) == list(right_headings) or left_headings[-1:] == right_headings[-1:]

    def _build_parent_context_doc(self, child: Document, selected_chunks: List[Document]) -> Document:
        if len(selected_chunks) <= 1:
            metadata = dict(child.metadata)
            metadata.update({
                "parent_context_strategy": self.parent_context_strategy,
                "parent_context_id": metadata.get("chunk_id"),
                "expanded_from_chunk_ids": [metadata.get("chunk_id")] if metadata.get("chunk_id") else [],
                "child_chunk_id": metadata.get("chunk_id"),
                "parent_context_chunk_count": 1,
                "context_assembly_action": "parent_context_single",
            })
            return Document(page_content=child.page_content, metadata=metadata)

        contents = []
        for chunk in selected_chunks:
            contents.append(chunk.page_content.strip())
        content = clean_text("\n\n".join(item for item in contents if item))
        metadata = dict(child.metadata)
        expanded_ids = [chunk.metadata.get("chunk_id") for chunk in selected_chunks if chunk.metadata.get("chunk_id")]
        metadata.update({
            "parent_context_strategy": self.parent_context_strategy,
            "parent_context_id": stable_hash(":".join(expanded_ids), length=24) if expanded_ids else metadata.get("chunk_id"),
            "expanded_from_chunk_ids": expanded_ids,
            "child_chunk_id": child.metadata.get("chunk_id"),
            "parent_context_chunk_count": len(selected_chunks),
            "parent_context_chars": len(content),
            "page_start": self._min_present(chunk.metadata.get("page_start") for chunk in selected_chunks),
            "page_end": self._max_present(chunk.metadata.get("page_end") for chunk in selected_chunks),
            "headings": self._merge_list_metadata(selected_chunks, "headings"),
            "context_assembly_action": "parent_context_expanded",
        })
        return Document(page_content=content, metadata=metadata)

    def _parent_context_debug(
        self,
        raw_count: int,
        expanded_docs: List[Document],
        expanded_chunk_count: int,
        deduped_count: int,
        missing_hits: int = 0,
    ) -> Dict[str, Any]:
        expanded_hit_count = sum(
            1 for doc in expanded_docs if doc.metadata.get("parent_context_chunk_count", 1) > 1
        )
        return {
            "enabled": self.parent_context_enabled,
            "strategy": self.parent_context_strategy,
            "raw_hit_count": raw_count,
            "final_context_doc_count": len(expanded_docs),
            "expanded_hit_count": expanded_hit_count,
            "expanded_chunk_count": expanded_chunk_count,
            "deduped_context_docs": deduped_count,
            "missing_hit_count": missing_hits,
            "window_chunks": self.parent_context_window_chunks,
            "page_window": self.parent_context_page_window,
            "same_heading_only": self.parent_context_same_heading_only,
            "max_chars_per_hit": self.parent_context_max_chars_per_hit,
            "expanded_chars": sum(len(doc.page_content or "") for doc in expanded_docs),
        }

    @classmethod
    def get_supported_categories(cls) -> List[str]:
        return []

    @classmethod
    def get_supported_difficulties(cls) -> List[str]:
        return []

    def get_manifest_file_hashes(self) -> Dict[str, str]:
        return {
            record["relative_path"]: record["file_hash"]
            for record in sorted(self.document_records, key=lambda item: item["relative_path"])
        }

    def _discover_pdf_files(self) -> List[Path]:
        all_files = sorted(
            path for path in self.data_path.rglob("*")
            if path.is_file() and path.suffix.lower() in self.SUPPORTED_EXTENSIONS
        )
        filtered_files = [path for path in all_files if self._matches_file_filter(path)]
        self.total_candidate_files = len(filtered_files)

        start = max(self.offset, 0)
        end = start + self.limit if self.limit is not None else None
        selected = filtered_files[start:end]
        self.selected_files = [path.relative_to(self.data_path).as_posix() for path in selected]
        self.build_scope = self._build_scope(filtered_files, selected)
        return selected

    def _load_pdf_file(self, pdf_file: Path) -> None:
        relative_path = pdf_file.relative_to(self.data_path).as_posix()
        file_hash = file_sha256(pdf_file)
        doc_id = stable_hash(f"{relative_path}:{file_hash}", length=24)
        if self._converter is None and not self.docling_cache_enabled:
            self._converter = create_docling_converter(**self.parser_options)
        load_result = load_docling_document(
            pdf_file,
            self._converter,
            parser_mode=self.parser_mode,
            parser_options=self.parser_options,
            cache_dir=self.docling_cache_path,
            cache_enabled=self.docling_cache_enabled,
            relative_path=relative_path,
            file_hash=file_hash,
        )

        if load_result.error:
            self.failed_documents.append({
                "source": str(pdf_file),
                "relative_path": relative_path,
                "file_name": pdf_file.name,
                "parser_name": "docling",
                "parser_version": load_result.parser_version,
                "parser_mode": self.parser_mode,
                "parser_options": self.parser_options,
                "parser_warnings": load_result.warnings,
                "error": load_result.error,
            })
            logger.warning("Failed to load %s: %s", pdf_file, load_result.error)
            return

        doc_type, confidence = classify_document(pdf_file, load_result.preview_text)
        record = {
            "doc_id": doc_id,
            "source": str(pdf_file),
            "relative_path": relative_path,
            "file_name": pdf_file.name,
            "file_ext": pdf_file.suffix.lower(),
            "file_size": pdf_file.stat().st_size,
            "file_hash": file_hash,
            "source_channel": "local_file",
            "page_count": load_result.page_count,
            "char_count": load_result.char_count,
            "empty_pages": 0,
            "avg_chars_per_page": (
                load_result.char_count / load_result.page_count
                if load_result.page_count else 0
            ),
            "doc_type": doc_type,
            "classification_confidence": confidence,
            "parser_name": "docling",
            "parser_version": load_result.parser_version,
            "parser_mode": load_result.parser_mode,
            "parser_options": load_result.parser_options,
            "docling_cache_hit": load_result.cache_hit,
            "docling_cache_key": load_result.cache_key,
            "docling_cache_path": load_result.cache_path,
            "parser_warnings": load_result.warnings,
            "warning_count": len(load_result.warnings),
            "has_parser_warnings": bool(load_result.warnings),
            "parse_quality": "suspect" if load_result.warnings else "ok",
        }
        self.document_records.append(record)
        self.documents.append(
            Document(
                page_content=load_result.markdown_text,
                metadata={**record, "document_role": "docling_document"},
            )
        )
        self._append_chunks(record, load_result.document)

        # Drop the heavy Docling document reference as soon as its chunks exist.
        load_result.document = None

    def _can_reuse_cached_file(self, pdf_file: Path, cached_chunks: List[Document]) -> bool:
        if not cached_chunks:
            return False
        cached_hash = cached_chunks[0].metadata.get("file_hash")
        if not cached_hash:
            return False
        return cached_hash == file_sha256(pdf_file)

    def _load_cached_pdf_file(self, pdf_file: Path, cached_chunks: List[Document]) -> None:
        relative_path = pdf_file.relative_to(self.data_path).as_posix()
        logger.info("Reusing cached chunks for unchanged PDF: %s", relative_path)

        record = self._record_from_chunk_metadata(cached_chunks[0].metadata)
        record["chunk_cache_hit"] = True
        record["docling_cache_hit"] = None
        self.document_records.append(record)

        copied_chunks = []
        for chunk in cached_chunks:
            copied = Document(
                page_content=chunk.page_content,
                metadata=dict(chunk.metadata),
            )
            copied_chunks.append(copied)
            self.chunks.append(copied)
            chunk_id = copied.metadata.get("chunk_id")
            if chunk_id:
                self.parent_child_map[chunk_id] = copied.metadata.get("doc_id")

        self.documents.append(
            Document(
                page_content="\n\n".join(chunk.page_content for chunk in copied_chunks),
                metadata={**record, "document_role": "cached_docling_document"},
            )
        )

    def _chunk_headings(self, chunk: Any) -> List[str]:
        meta = getattr(chunk, "meta", None)
        headings = getattr(meta, "headings", None) if meta is not None else None
        if not headings:
            return []
        return [str(heading) for heading in headings if heading]

    def _chunk_item_labels(self, chunk: Any) -> List[str]:
        labels = []
        for item in self._chunk_doc_items(chunk):
            label = getattr(item, "label", None)
            if label is not None:
                labels.append(str(label))
        return sorted(set(labels))

    def _chunk_page_range(self, chunk: Any) -> tuple[Optional[int], Optional[int]]:
        page_numbers = []
        for item in self._chunk_doc_items(chunk):
            for prov in getattr(item, "prov", None) or []:
                page_no = getattr(prov, "page_no", None)
                if page_no is not None:
                    page_numbers.append(int(page_no))
        if not page_numbers:
            return None, None
        return min(page_numbers), max(page_numbers)

    def _chunk_doc_items(self, chunk: Any) -> Iterable[Any]:
        meta = getattr(chunk, "meta", None)
        return getattr(meta, "doc_items", None) or []

    def _append_chunks(self, record: Dict[str, Any], dl_doc: Any) -> None:
        if dl_doc is None:
            return
        if self._chunker is None:
            self._chunker = self._create_chunker()

        doc_id = record["doc_id"]
        doc_chunk_index = 0
        raw_chunks: List[Document] = []
        for raw_chunk in self._chunker.chunk(dl_doc):
            text = clean_text(getattr(raw_chunk, "text", "") or "")
            if not text:
                continue

            content_hash = stable_hash(text, length=24)
            chunk_id = stable_hash(f"{doc_id}:{doc_chunk_index}:{content_hash}", length=24)
            page_start, page_end = self._chunk_page_range(raw_chunk)
            metadata = {
                **record,
                "chunk_id": chunk_id,
                "parent_id": doc_id,
                "chunk_index": doc_chunk_index,
                "chunk_size": len(text),
                "content_hash": content_hash,
                "chunk_strategy": self.CHUNK_STRATEGY,
                "document_role": "docling_chunk",
                "headings": self._chunk_headings(raw_chunk),
                "page_start": page_start,
                "page_end": page_end,
                "doc_item_labels": self._chunk_item_labels(raw_chunk),
            }
            raw_chunks.append(Document(page_content=text, metadata=metadata))
            doc_chunk_index += 1

        processor = ChunkQualityProcessor(self.chunk_quality_config)
        processed_chunks, quality_stats = processor.process(raw_chunks)
        self._merge_chunk_quality_stats(quality_stats)
        for final_index, chunk in enumerate(processed_chunks):
            chunk.metadata["chunk_index"] = final_index
            chunk.metadata["chunk_strategy"] = self.CHUNK_STRATEGY
            self.chunks.append(chunk)
            chunk_id = chunk.metadata.get("chunk_id")
            if chunk_id:
                self.parent_child_map[chunk_id] = doc_id

    def _matches_file_filter(self, path: Path) -> bool:
        if not self.file_filter:
            return True

        filter_text = self.file_filter.strip()
        relative_path = path.relative_to(self.data_path).as_posix()
        if Path(filter_text).is_absolute():
            try:
                return path.resolve() == Path(filter_text).resolve()
            except OSError:
                return False

        filter_lower = filter_text.replace("\\", "/").lower()
        return (
            relative_path.lower() == filter_lower
            or path.name.lower() == filter_lower
            or filter_lower in relative_path.lower()
        )

    def _build_scope(self, filtered_files: List[Path], selected_files: List[Path]) -> str:
        if self.file_filter or self.offset > 0 or self.limit is not None:
            return "sample"
        if len(selected_files) != len(filtered_files):
            return "sample"
        return "full"

    def _build_parser_options(self) -> Dict[str, Any]:
        return build_parser_options(
            parser_mode=self.parser_mode,
            do_table_structure=self.docling_do_table_structure,
            batch_size=self.docling_batch_size,
            queue_max_size=self.docling_queue_max_size,
        )

    def _create_chunker(self) -> HybridChunker:
        tokenizer = AutoTokenizer.from_pretrained(self.chunk_tokenizer_model)
        docling_tokenizer = HuggingFaceTokenizer(
            tokenizer=tokenizer,
            max_tokens=self.chunk_max_tokens,
        )
        logger.info(
            "Using HybridChunker tokenizer %s with max_tokens=%s",
            self.chunk_tokenizer_model,
            self.chunk_max_tokens,
        )
        return HybridChunker(
            tokenizer=docling_tokenizer,
            repeat_table_header=True,
            merge_peers=True,
        )

    def _document_records_from_chunks(self, chunks: List[Document]) -> List[Dict[str, Any]]:
        by_doc_id: Dict[str, Dict[str, Any]] = {}
        for chunk in chunks:
            doc_id = chunk.metadata.get("doc_id")
            if not doc_id or doc_id in by_doc_id:
                continue
            record = self._record_from_chunk_metadata(chunk.metadata)
            record["chunk_cache_hit"] = True
            record["docling_cache_hit"] = None
            by_doc_id[doc_id] = record
        return list(by_doc_id.values())

    def _record_from_chunk_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        record = dict(metadata)
        for key in [
            "chunk_id",
            "parent_id",
            "chunk_index",
            "chunk_size",
            "content_hash",
            "chunk_strategy",
            "document_role",
            "headings",
            "page_start",
            "page_end",
            "doc_item_labels",
            "chunk_size_bucket",
            "chunk_quality",
            "chunk_quality_reason",
            "has_financial_evidence",
            "is_table_like",
            "is_boilerplate",
            "merged_from_chunk_ids",
            "merged_title_chunks",
            "original_chunk_count",
            "parent_chunk_id",
            "is_split_from_long_chunk",
            "sub_chunk_index",
            "original_chunk_size",
            "table_header",
            "rrf_score",
        ]:
            record.pop(key, None)
        return record

    def _merge_list_metadata(self, docs: List[Document], key: str) -> List[Any]:
        values = []
        for doc in docs:
            for value in doc.metadata.get(key) or []:
                if value not in values:
                    values.append(value)
        return values

    def _min_present(self, values: Iterable[Any]) -> Optional[Any]:
        present = [value for value in values if value is not None]
        return min(present) if present else None

    def _max_present(self, values: Iterable[Any]) -> Optional[Any]:
        present = [value for value in values if value is not None]
        return max(present) if present else None

    def _merge_chunk_quality_stats(self, stats: ChunkQualityStats) -> None:
        self.chunk_quality_stats.raw_chunk_count += stats.raw_chunk_count
        self.chunk_quality_stats.final_chunk_count += stats.final_chunk_count
        self.chunk_quality_stats.boilerplate_dropped += stats.boilerplate_dropped
        self.chunk_quality_stats.short_chunks_merged += stats.short_chunks_merged
        self.chunk_quality_stats.title_chunks_merged += stats.title_chunks_merged
        self.chunk_quality_stats.long_chunks_split += stats.long_chunks_split
        self.chunk_quality_stats.split_child_chunks += stats.split_child_chunks

    def _chunk_quality_statistics(self) -> Dict[str, Any]:
        stats = self.chunk_quality_stats.to_dict()
        buckets: Dict[str, int] = {}
        qualities: Dict[str, int] = {}
        for chunk in self.chunks:
            bucket = chunk.metadata.get("chunk_size_bucket", "unknown")
            quality = chunk.metadata.get("chunk_quality", "unknown")
            buckets[bucket] = buckets.get(bucket, 0) + 1
            qualities[quality] = qualities.get(quality, 0) + 1
        stats["size_buckets"] = buckets
        stats["quality_counts"] = qualities
        sorted_chunks = sorted(
            self.chunks,
            key=lambda item: item.metadata.get("chunk_size", len(item.page_content)),
        )
        stats["shortest_examples"] = [self._chunk_example(chunk) for chunk in sorted_chunks[:20]]
        stats["longest_examples"] = [self._chunk_example(chunk) for chunk in reversed(sorted_chunks[-20:])]
        if not stats["raw_chunk_count"]:
            stats["raw_chunk_count"] = len(self.chunks)
        if not stats["final_chunk_count"]:
            stats["final_chunk_count"] = len(self.chunks)
        return stats

    def _chunk_example(self, chunk: Document) -> Dict[str, Any]:
        text = " ".join((chunk.page_content or "").split())
        return {
            "file_name": chunk.metadata.get("file_name"),
            "page_start": chunk.metadata.get("page_start"),
            "page_end": chunk.metadata.get("page_end"),
            "chunk_id": chunk.metadata.get("chunk_id"),
            "chunk_size": chunk.metadata.get("chunk_size", len(chunk.page_content)),
            "chunk_quality": chunk.metadata.get("chunk_quality"),
            "chunk_quality_reason": chunk.metadata.get("chunk_quality_reason"),
            "chunk_size_bucket": chunk.metadata.get("chunk_size_bucket"),
            "preview": text[:220],
        }
