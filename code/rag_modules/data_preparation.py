import logging
from pathlib import Path
from typing import Any, Dict, List

from langchain_core.documents import Document

from .ingestion import classify_document, load_pdf_pages, stable_hash, write_ingestion_reports
from .ingestion.utils import file_sha256


logger = logging.getLogger(__name__)


class DataPreparationModule:
    """Prepare PDF documents for the RAG pipeline."""

    SUPPORTED_EXTENSIONS = {".pdf"}

    def __init__(self, data_path: str):
        self.data_path = Path(data_path).resolve()
        self.documents: List[Document] = []
        self.chunks: List[Document] = []
        self.parent_child_map: Dict[str, str] = {}
        self.document_records: List[Dict[str, Any]] = []
        self.failed_documents: List[Dict[str, Any]] = []

    def load_documents(self) -> List[Document]:
        logger.info("Loading PDF documents from %s", self.data_path)
        if not self.data_path.exists():
            raise FileNotFoundError(f"Data path does not exist: {self.data_path}")

        self.documents = []
        self.document_records = []
        self.failed_documents = []

        for pdf_file in self._discover_pdf_files():
            self._load_pdf_file(pdf_file)

        logger.info(
            "Loaded %s page documents from %s PDF files",
            len(self.documents),
            len(self.document_records),
        )
        return self.documents

    def chunk_documents(self) -> List[Document]:
        """Stage 1 baseline: use page-level documents as retrievable chunks."""
        if not self.documents:
            raise ValueError("Please load documents before chunking.")

        chunks: List[Document] = []
        for index, doc in enumerate(self.documents):
            chunk_id = stable_hash(
                f"{doc.metadata['doc_id']}:{doc.metadata['page_number']}:{doc.metadata['content_hash']}",
                length=24,
            )
            metadata = dict(doc.metadata)
            metadata.update({
                "chunk_id": chunk_id,
                "parent_id": doc.metadata["doc_id"],
                "chunk_index": index,
                "chunk_size": len(doc.page_content),
                "document_role": "page_chunk",
            })
            chunks.append(Document(page_content=doc.page_content, metadata=metadata))
            self.parent_child_map[chunk_id] = doc.metadata["doc_id"]

        self.chunks = chunks
        logger.info("Created %s page-level baseline chunks", len(chunks))
        return chunks

    def get_statistics(self) -> Dict[str, Any]:
        total_pages = sum(record["page_count"] for record in self.document_records)
        total_characters = sum(record["char_count"] for record in self.document_records)
        empty_pages = sum(record["empty_pages"] for record in self.document_records)
        doc_types: Dict[str, int] = {}
        for record in self.document_records:
            doc_type = record.get("doc_type", "unknown")
            doc_types[doc_type] = doc_types.get(doc_type, 0) + 1

        return {
            "total_files": len(self.document_records),
            "total_documents": len(self.documents),
            "total_pages": total_pages,
            "total_chunks": len(self.chunks),
            "total_characters": total_characters,
            "failed_documents": len(self.failed_documents),
            "empty_pages": empty_pages,
            "empty_page_ratio": empty_pages / total_pages if total_pages else 0,
            "avg_chars_per_page": total_characters / total_pages if total_pages else 0,
            "avg_chunk_size": (
                sum(chunk.metadata.get("chunk_size", 0) for chunk in self.chunks) / len(self.chunks)
                if self.chunks else 0
            ),
            "doc_types": doc_types,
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
                "page_number": doc.metadata.get("page_number"),
                "page_count": doc.metadata.get("page_count"),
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
        parent_ids = []
        for chunk in child_chunks:
            parent_id = chunk.metadata.get("parent_id") or chunk.metadata.get("doc_id")
            if parent_id and parent_id not in parent_ids:
                parent_ids.append(parent_id)

        parent_docs = []
        for parent_id in parent_ids:
            pages = [doc for doc in self.documents if doc.metadata.get("doc_id") == parent_id]
            if not pages:
                continue
            combined_text = "\n\n".join(page.page_content for page in pages if page.page_content)
            metadata = dict(pages[0].metadata)
            metadata.update({
                "document_role": "parent_document",
                "page_start": 1,
                "page_end": pages[0].metadata.get("page_count"),
            })
            parent_docs.append(Document(page_content=combined_text, metadata=metadata))
        return parent_docs

    @classmethod
    def get_supported_categories(cls) -> List[str]:
        return []

    @classmethod
    def get_supported_difficulties(cls) -> List[str]:
        return []

    def _discover_pdf_files(self) -> List[Path]:
        return sorted(
            path for path in self.data_path.rglob("*")
            if path.is_file() and path.suffix.lower() in self.SUPPORTED_EXTENSIONS
        )

    def _load_pdf_file(self, pdf_file: Path) -> None:
        relative_path = pdf_file.relative_to(self.data_path).as_posix()
        file_hash = file_sha256(pdf_file)
        doc_id = stable_hash(f"{relative_path}:{file_hash}", length=24)
        load_result = load_pdf_pages(pdf_file)

        if load_result.error:
            self.failed_documents.append({
                "source": str(pdf_file),
                "relative_path": relative_path,
                "file_name": pdf_file.name,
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
            "empty_pages": load_result.empty_pages,
            "avg_chars_per_page": (
                load_result.char_count / load_result.page_count
                if load_result.page_count else 0
            ),
            "doc_type": doc_type,
            "classification_confidence": confidence,
            "parser_name": "pypdf",
        }
        self.document_records.append(record)

        for page in load_result.pages:
            content_hash = stable_hash(page.text, length=24)
            metadata = {
                **record,
                "page_number": page.page_number,
                "content_hash": content_hash,
                "document_role": "page",
            }
            self.documents.append(Document(page_content=page.text, metadata=metadata))
