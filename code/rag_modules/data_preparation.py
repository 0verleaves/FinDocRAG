import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from docling.chunking import HybridChunker
from docling.document_converter import DocumentConverter
from langchain_core.documents import Document

from .ingestion import classify_document, clean_text, load_docling_document, stable_hash, write_ingestion_reports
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
    ):
        self.data_path = Path(data_path).resolve()
        self.limit = limit
        self.offset = offset
        self.file_filter = file_filter
        self.documents: List[Document] = []
        self.chunks: List[Document] = []
        self.parent_child_map: Dict[str, str] = {}
        self.document_records: List[Dict[str, Any]] = []
        self.failed_documents: List[Dict[str, Any]] = []
        self.selected_files: List[str] = []
        self.total_candidate_files = 0
        self.build_scope = "full"
        self._converter: Optional[DocumentConverter] = None
        self._chunker: Optional[HybridChunker] = None

    def load_documents(self) -> List[Document]:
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
        self._converter = DocumentConverter()
        self._chunker = HybridChunker(repeat_table_header=True, merge_peers=True)

        pdf_files = self._discover_pdf_files()
        for pdf_file in pdf_files:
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
            "total_documents": len(self.documents),
            "total_pages": total_pages,
            "total_chunks": len(self.chunks),
            "total_characters": total_characters,
            "failed_documents": len(self.failed_documents),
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
        load_result = load_docling_document(pdf_file, self._converter)

        if load_result.error:
            self.failed_documents.append({
                "source": str(pdf_file),
                "relative_path": relative_path,
                "file_name": pdf_file.name,
                "parser_name": "docling",
                "parser_version": load_result.parser_version,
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
            self._chunker = HybridChunker(repeat_table_header=True, merge_peers=True)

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
