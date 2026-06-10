from dataclasses import dataclass
from contextlib import redirect_stderr
from importlib.metadata import PackageNotFoundError, version
from io import StringIO
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions
from docling.document_converter import DocumentConverter, PdfFormatOption

from .docling_cache import DoclingDocumentCache


@dataclass
class DoclingLoadResult:
    document: Optional[Any]
    markdown_text: str
    preview_text: str
    page_count: int
    char_count: int
    parser_version: str
    parser_mode: str
    parser_options: Dict[str, Any]
    warnings: List[str]
    error: Optional[str] = None
    cache_hit: bool = False
    cache_key: Optional[str] = None
    cache_path: Optional[str] = None


class _WarningCaptureHandler(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages: List[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(self.format(record))


def get_docling_version() -> str:
    try:
        return version("docling")
    except PackageNotFoundError:
        return "unknown"


def create_docling_converter(
    parser_mode: str = "docling_no_ocr",
    do_ocr: bool = False,
    do_table_structure: bool = True,
    force_backend_text: bool = True,
    force_full_page_ocr: bool = False,
    batch_size: int = 1,
    queue_max_size: int = 8,
) -> DocumentConverter:
    pipeline_options = PdfPipelineOptions(
        do_ocr=do_ocr,
        do_table_structure=do_table_structure,
        force_backend_text=force_backend_text,
        ocr_batch_size=batch_size,
        layout_batch_size=batch_size,
        table_batch_size=batch_size,
        queue_max_size=queue_max_size,
    )
    if hasattr(pipeline_options.ocr_options, "force_full_page_ocr"):
        pipeline_options.ocr_options.force_full_page_ocr = force_full_page_ocr

    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
        }
    )


def build_parser_options(
    parser_mode: str = "docling_no_ocr",
    do_table_structure: bool = True,
    batch_size: int = 1,
    queue_max_size: int = 8,
) -> Dict[str, Any]:
    if parser_mode == "docling_ocr":
        do_ocr = True
        force_backend_text = False
        force_full_page_ocr = False
    elif parser_mode == "docling_no_ocr":
        do_ocr = False
        force_backend_text = True
        force_full_page_ocr = False
    else:
        raise ValueError(f"Unsupported parser mode: {parser_mode}")

    return {
        "parser_mode": parser_mode,
        "do_ocr": do_ocr,
        "do_table_structure": do_table_structure,
        "force_backend_text": force_backend_text,
        "force_full_page_ocr": force_full_page_ocr,
        "batch_size": batch_size,
        "queue_max_size": queue_max_size,
    }


def load_docling_document(
    file_path: Path,
    converter: Optional[DocumentConverter] = None,
    parser_mode: str = "docling_no_ocr",
    parser_options: Optional[Dict[str, Any]] = None,
    cache_dir: Optional[Path] = None,
    cache_enabled: bool = False,
    relative_path: Optional[str] = None,
    file_hash: Optional[str] = None,
) -> DoclingLoadResult:
    parser_version = get_docling_version()
    parser_options = parser_options or build_parser_options(parser_mode)
    docling_cache = None
    if cache_enabled and cache_dir and relative_path and file_hash:
        docling_cache = DoclingDocumentCache(cache_dir)
        cache_entry = docling_cache.load(
            relative_path=relative_path,
            file_hash=file_hash,
            parser_version=parser_version,
            parser_mode=parser_mode,
            parser_options=parser_options,
        )
        if cache_entry is not None:
            markdown_text = _export_markdown(cache_entry.document)
            warnings = list(cache_entry.metadata.get("parser_warnings", []))
            return DoclingLoadResult(
                document=cache_entry.document,
                markdown_text=markdown_text,
                preview_text=markdown_text[:4000],
                page_count=_page_count(cache_entry.document),
                char_count=len(markdown_text),
                parser_version=parser_version,
                parser_mode=parser_mode,
                parser_options=parser_options,
                warnings=warnings,
                cache_hit=True,
                cache_key=cache_entry.cache_key,
                cache_path=str(cache_entry.document_path),
            )

    converter = converter or create_docling_converter(**parser_options)
    warning_handler = _WarningCaptureHandler()
    warning_handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
    docling_logger = logging.getLogger("docling")
    docling_logger.addHandler(warning_handler)
    stderr_buffer = StringIO()

    try:
        with redirect_stderr(stderr_buffer):
            result = converter.convert(str(file_path))
        document = result.document
        markdown_text = _export_markdown(document)
        warnings = _combined_warnings(warning_handler.messages, stderr_buffer.getvalue())
        cache_key = None
        cache_path = None
        if docling_cache is not None:
            cache_key = docling_cache.save(
                document=document,
                relative_path=relative_path or file_path.name,
                file_hash=file_hash or "",
                parser_version=parser_version,
                parser_mode=parser_mode,
                parser_options=parser_options,
                page_count=_page_count(document),
                char_count=len(markdown_text),
                warnings=warnings,
            )
            cache_path = str(docling_cache.cache_dir / f"{cache_key}.docling.json")
        return DoclingLoadResult(
            document=document,
            markdown_text=markdown_text,
            preview_text=markdown_text[:4000],
            page_count=_page_count(document),
            char_count=len(markdown_text),
            parser_version=parser_version,
            parser_mode=parser_mode,
            parser_options=parser_options,
            warnings=warnings,
            cache_hit=False,
            cache_key=cache_key,
            cache_path=cache_path,
        )
    except Exception as exc:
        warnings = _combined_warnings(warning_handler.messages, stderr_buffer.getvalue())
        return DoclingLoadResult(
            document=None,
            markdown_text="",
            preview_text="",
            page_count=0,
            char_count=0,
            parser_version=parser_version,
            parser_mode=parser_mode,
            parser_options=parser_options,
            warnings=warnings,
            error=str(exc),
        )
    finally:
        docling_logger.removeHandler(warning_handler)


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


def _combined_warnings(log_messages: List[str], stderr_text: str) -> List[str]:
    warnings = [message for message in log_messages if _is_relevant_warning(message)]
    for line in stderr_text.splitlines():
        stripped = line.strip()
        if _is_relevant_warning(stripped):
            warnings.append(stripped)
    return warnings


def _is_relevant_warning(message: str) -> bool:
    if not message:
        return False

    lowered = message.lower()
    ignored_fragments = [
        "loading weights",
        "it/s]",
        "ignored error while writing commit hash",
        "permission denied",
        "unauthenticated requests to the hf hub",
    ]
    if any(fragment in lowered for fragment in ignored_fragments):
        return False

    relevant_fragments = [
        "stage preprocess failed",
        "std::bad_alloc",
        "traceback",
        "exception",
        "error",
        "warning",
        "failed",
    ]
    return any(fragment in lowered for fragment in relevant_fragments)
