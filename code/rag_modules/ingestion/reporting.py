import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, Tuple


def write_ingestion_reports(
    output_dir: Path,
    statistics: Dict[str, Any],
    document_records: Iterable[Dict[str, Any]],
    failed_documents: Iterable[Dict[str, Any]],
) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = output_dir / f"ingestion_report_{timestamp}.json"
    md_path = output_dir / f"ingestion_report_{timestamp}.md"

    records = list(document_records)
    failures = list(failed_documents)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "statistics": statistics,
        "documents": records,
        "failed_documents": failures,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown(payload), encoding="utf-8")
    return json_path, md_path


def _render_markdown(payload: Dict[str, Any]) -> str:
    stats = payload["statistics"]
    lines = [
        "# Ingestion Report",
        "",
        f"- Generated at: {payload['generated_at']}",
        f"- Files: {stats.get('total_files', 0)}",
        f"- Candidate files: {stats.get('total_candidate_files', 0)}",
        f"- Build scope: {stats.get('build_scope', 'unknown')}",
        f"- Parser mode: {stats.get('parser_mode', 'unknown')}",
        f"- Docling cache enabled: {stats.get('docling_cache_enabled', False)}",
        f"- Docling cache hits: {stats.get('docling_cache_hits', 0)}",
        f"- Docling cache misses: {stats.get('docling_cache_misses', 0)}",
        f"- Docling cache hit rate: {stats.get('docling_cache_hit_rate', 0):.1%}",
        f"- Selected files: {len(stats.get('selected_files', []))}",
        f"- Pages: {stats.get('total_pages', 0)}",
        f"- Characters: {stats.get('total_characters', 0)}",
        f"- Empty page ratio: {stats.get('empty_page_ratio', 0):.2%}",
        f"- Chunks: {stats.get('total_chunks', 0)}",
        f"- Average chunk size: {stats.get('avg_chunk_size', 0):.1f}",
        f"- Short chunks (<100 chars): {stats.get('short_chunks', 0)}",
        f"- Long chunks (>2500 chars): {stats.get('long_chunks', 0)}",
        f"- Chunks missing required metadata: {stats.get('chunks_missing_required_metadata', 0)}",
        f"- Parser warnings: {stats.get('warning_count', 0)}",
        f"- Suspect documents: {stats.get('suspect_documents', 0)}",
        "",
        "## Document Types",
        "",
    ]

    for doc_type, count in sorted(stats.get("doc_types", {}).items()):
        lines.append(f"- {doc_type}: {count}")

    lines.extend(["", "## Chunks By Document Type", ""])
    for doc_type, count in sorted(stats.get("chunks_by_doc_type", {}).items()):
        lines.append(f"- {doc_type}: {count}")

    lines.extend(["", "## Selected Files", ""])
    selected_files = stats.get("selected_files", [])
    if selected_files:
        for selected_file in selected_files:
            lines.append(f"- {selected_file}")
    else:
        lines.append("- None")

    lines.extend(["", "## Low Text Density Documents", ""])
    low_density = [
        record for record in payload["documents"]
        if record.get("page_count", 0) and record.get("avg_chars_per_page", 0) < 800
    ]
    if low_density:
        for record in low_density:
            lines.append(
                f"- {record['file_name']}: {record['avg_chars_per_page']:.1f} chars/page"
            )
    else:
        lines.append("- None")

    lines.extend(["", "## Parsed Documents", ""])
    for record in payload["documents"]:
        lines.append(
            "- "
            f"{record.get('file_name')}: parser={record.get('parser_name')}"
            f" {record.get('parser_version', '')}, "
            f"mode={record.get('parser_mode', 'unknown')}, "
            f"pages={record.get('page_count')}, chars={record.get('char_count')}, "
            f"cache_hit={record.get('docling_cache_hit')}, "
            f"doc_type={record.get('doc_type')}, "
            f"quality={record.get('parse_quality', 'unknown')}"
        )

    lines.extend(["", "## Parser Warnings", ""])
    warning_records = [
        record for record in payload["documents"]
        if record.get("parser_warnings")
    ]
    if warning_records:
        for record in warning_records:
            lines.append(f"- {record.get('file_name')}: {len(record.get('parser_warnings', []))} warning(s)")
            for warning in record.get("parser_warnings", [])[:5]:
                lines.append(f"  - {warning}")
    else:
        lines.append("- None")

    lines.extend(["", "## Failed Documents", ""])
    if payload["failed_documents"]:
        for failure in payload["failed_documents"]:
            lines.append(f"- {failure.get('file_name')}: {failure.get('error')}")
    else:
        lines.append("- None")

    return "\n".join(lines) + "\n"
