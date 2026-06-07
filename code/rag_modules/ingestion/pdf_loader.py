import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from pypdf import PdfReader

from .utils import clean_text


logger = logging.getLogger(__name__)
logging.getLogger("pypdf").setLevel(logging.ERROR)


@dataclass
class PDFPage:
    page_number: int
    text: str


@dataclass
class PDFLoadResult:
    path: Path
    page_count: int = 0
    pages: List[PDFPage] = field(default_factory=list)
    error: Optional[str] = None

    @property
    def char_count(self) -> int:
        return sum(len(page.text) for page in self.pages)

    @property
    def empty_pages(self) -> int:
        return sum(1 for page in self.pages if not page.text)

    @property
    def preview_text(self) -> str:
        return "\n".join(page.text for page in self.pages[:3])[:4000]


def load_pdf_pages(path: Path) -> PDFLoadResult:
    result = PDFLoadResult(path=path)
    try:
        reader = PdfReader(str(path))
        result.page_count = len(reader.pages)
        for index, page in enumerate(reader.pages, start=1):
            try:
                text = clean_text(page.extract_text() or "")
            except Exception as exc:
                logger.warning("Failed to extract page %s from %s: %s", index, path, exc)
                text = ""
            result.pages.append(PDFPage(page_number=index, text=text))
    except Exception as exc:
        result.error = f"{type(exc).__name__}: {exc}"
    return result
