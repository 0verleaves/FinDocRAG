import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from docling_core.types.doc import DoclingDocument

from .utils import stable_hash


@dataclass
class DoclingCacheEntry:
    document: DoclingDocument
    metadata: Dict[str, Any]
    cache_key: str
    document_path: Path
    metadata_path: Path


class DoclingDocumentCache:
    """Persistent cache for DoclingDocument JSON output."""

    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)

    def load(
        self,
        *,
        relative_path: str,
        file_hash: str,
        parser_version: str,
        parser_mode: str,
        parser_options: Dict[str, Any],
    ) -> Optional[DoclingCacheEntry]:
        cache_key = self.build_key(
            relative_path=relative_path,
            file_hash=file_hash,
            parser_version=parser_version,
            parser_mode=parser_mode,
            parser_options=parser_options,
        )
        document_path, metadata_path = self._paths(cache_key)
        if not document_path.exists() or not metadata_path.exists():
            return None

        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if not self._metadata_matches(
                metadata,
                relative_path=relative_path,
                file_hash=file_hash,
                parser_version=parser_version,
                parser_mode=parser_mode,
                parser_options=parser_options,
            ):
                return None
            document = DoclingDocument.load_from_json(document_path)
        except Exception:
            return None

        return DoclingCacheEntry(
            document=document,
            metadata=metadata,
            cache_key=cache_key,
            document_path=document_path,
            metadata_path=metadata_path,
        )

    def save(
        self,
        *,
        document: Any,
        relative_path: str,
        file_hash: str,
        parser_version: str,
        parser_mode: str,
        parser_options: Dict[str, Any],
        page_count: int,
        char_count: int,
        warnings: list[str],
    ) -> str:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_key = self.build_key(
            relative_path=relative_path,
            file_hash=file_hash,
            parser_version=parser_version,
            parser_mode=parser_mode,
            parser_options=parser_options,
        )
        document_path, metadata_path = self._paths(cache_key)
        document.save_as_json(document_path)
        metadata = {
            "cache_key": cache_key,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "relative_path": relative_path,
            "file_hash": file_hash,
            "parser_version": parser_version,
            "parser_mode": parser_mode,
            "parser_options": parser_options,
            "page_count": page_count,
            "char_count": char_count,
            "parser_warnings": warnings,
        }
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return cache_key

    def build_key(
        self,
        *,
        relative_path: str,
        file_hash: str,
        parser_version: str,
        parser_mode: str,
        parser_options: Dict[str, Any],
    ) -> str:
        payload = {
            "relative_path": relative_path,
            "file_hash": file_hash,
            "parser_version": parser_version,
            "parser_mode": parser_mode,
            "parser_options": parser_options,
        }
        return stable_hash(json.dumps(payload, ensure_ascii=False, sort_keys=True), length=32)

    def _paths(self, cache_key: str) -> tuple[Path, Path]:
        return (
            self.cache_dir / f"{cache_key}.docling.json",
            self.cache_dir / f"{cache_key}.meta.json",
        )

    def _metadata_matches(
        self,
        metadata: Dict[str, Any],
        *,
        relative_path: str,
        file_hash: str,
        parser_version: str,
        parser_mode: str,
        parser_options: Dict[str, Any],
    ) -> bool:
        return (
            metadata.get("relative_path") == relative_path
            and metadata.get("file_hash") == file_hash
            and metadata.get("parser_version") == parser_version
            and metadata.get("parser_mode") == parser_mode
            and metadata.get("parser_options") == parser_options
        )
