import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from langchain_core.documents import Document
from transformers import AutoTokenizer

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
    CHUNK_STRATEGY = "docling_hybrid_v1"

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
        self.documents: List[Document] = []
        self.chunks: List[Document] = []
        self.parent_child_map: Dict[str, str] = {}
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
        # Stage 2 does not add a parent-child retriever. Use the retrieved chunks
        # themselves as generation context while preserving deterministic order.
        seen = set()
        parent_docs: List[Document] = []
        for chunk in child_chunks:
            key = chunk.metadata.get("chunk_id") or chunk.metadata.get("content_hash") or chunk.page_content
            if key in seen:
                continue
            seen.add(key)
            parent_docs.append(chunk)
        return parent_docs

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
            self.chunks.append(Document(page_content=text, metadata=metadata))
            self.parent_child_map[chunk_id] = doc_id
            doc_chunk_index += 1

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
            "rrf_score",
        ]:
            record.pop(key, None)
        return record
