from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Optional

from docling.document_converter import DocumentConverter


@dataclass
class DoclingLoadResult:
    document: Optional[Any]
    markdown_text: str
    preview_text: str
    page_count: int
    char_count: int
    parser_version: str
    error: Optional[str] = None


def get_docling_version() -> str:
    try:
        return version("docling")
    except PackageNotFoundError:
        return "unknown"


def load_docling_document(
    file_path: Path,
    converter: Optional[DocumentConverter] = None,
) -> DoclingLoadResult:
    parser_version = get_docling_version()
    converter = converter or DocumentConverter()

    try:
        result = converter.convert(str(file_path))
        document = result.document
        markdown_text = _export_markdown(document)
        return DoclingLoadResult(
            document=document,
            markdown_text=markdown_text,
            preview_text=markdown_text[:4000],
            page_count=_page_count(document),
            char_count=len(markdown_text),
            parser_version=parser_version,
        )
    except Exception as exc:
        return DoclingLoadResult(
            document=None,
            markdown_text="",
            preview_text="",
            page_count=0,
            char_count=0,
            parser_version=parser_version,
            error=str(exc),
        )


def _export_markdown(document: Any) -> str:
    if hasattr(document, "export_to_markdown"):
        return document.export_to_markdown() or ""
    if hasattr(document, "export_to_text"):
        return document.export_to_text() or ""
    return str(document)


def _page_count(document: Any) -> int:
    pages = getattr(document, "pages", None)
    if pages is None:
        return 0
    if isinstance(pages, dict):
        return len(pages)
    try:
        return len(pages)
    except TypeError:
        return 0
