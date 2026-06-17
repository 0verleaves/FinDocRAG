import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple


def write_reports(
    results: List[Dict[str, Any]],
    summary: Dict[str, Any],
    config_snapshot: Dict[str, Any],
    report_dir: Path,
    label: str = "eval",
) -> Tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = report_dir / f"{label}_{timestamp}.json"
    md_path = report_dir / f"{label}_{timestamp}.md"

    payload = {
        "summary": summary,
        "config": config_snapshot,
        "results": results,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_markdown_report(results, summary, config_snapshot), encoding="utf-8")
    return json_path, md_path


def _markdown_report(
    results: List[Dict[str, Any]],
    summary: Dict[str, Any],
    config_snapshot: Dict[str, Any],
) -> str:
    lines = [
        "# Financial RAG Evaluation Report",
        "",
        "## Summary",
        "",
        f"- Cases: {summary.get('case_count', 0)}",
        f"- Retrieval mode: {config_snapshot.get('retrieval_mode')}",
        f"- Top K: {config_snapshot.get('top_k')}",
        f"- Rerank enabled: {config_snapshot.get('rerank_enabled')}",
        "",
        "| Metric | Value |",
        "| --- | ---: |",
    ]
    for key in sorted(summary):
        if key == "case_count":
            continue
        lines.append(f"| `{key}` | {_format_value(summary[key])} |")

    lines.extend([
        "",
        "## Case Results",
        "",
        "| ID | Hit@K | Precision@K | Recall@K | Context Precision | Context Recall | MRR@K | NDCG@K | Claim Recall | Numeric Acc | Citation Acc | Abstention | Total ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for result in results:
        metrics = result.get("metrics", {})
        retrieval = metrics.get("retrieval", {})
        generation = metrics.get("generation", {})
        system = metrics.get("system", {})
        lines.append(
            "| {id} | {hit} | {precision} | {recall} | {context_precision} | {context_recall} | {mrr} | {ndcg} | {claim} | {num} | {cite} | {abstain} | {total} |".format(
                id=result.get("id"),
                hit=_format_value(retrieval.get("hit_rate_at_k")),
                precision=_format_value(retrieval.get("precision_at_k")),
                recall=_format_value(retrieval.get("recall_at_k")),
                context_precision=_format_value(retrieval.get("context_precision")),
                context_recall=_format_value(retrieval.get("context_recall")),
                mrr=_format_value(retrieval.get("mrr_at_k")),
                ndcg=_format_value(retrieval.get("ndcg_at_k")),
                claim=_format_value(generation.get("claim_recall")),
                num=_format_value(generation.get("numeric_accuracy")),
                cite=_format_value(generation.get("citation_attribution_accuracy")),
                abstain=_format_value(generation.get("abstention_accuracy")),
                total=_format_value(system.get("total_latency_ms")),
            )
        )

    failures = _failure_lines(results)
    if failures:
        lines.extend(["", "## Potential Regressions", ""])
        lines.extend(failures)

    lines.extend(["", "## Query Rewrite", ""])
    for result in results:
        query_plan = result.get("query_plan") or {}
        expanded_queries = query_plan.get("expanded_queries") or []
        if not expanded_queries:
            continue
        lines.append(f"### {result.get('id')}")
        lines.append(f"- Entities: {', '.join(query_plan.get('entities') or []) or 'n/a'}")
        lines.append(f"- Metrics: {', '.join(query_plan.get('metrics') or []) or 'n/a'}")
        lines.append(f"- Sections: {', '.join(query_plan.get('section_hints') or []) or 'n/a'}")
        for index, query in enumerate(expanded_queries, 1):
            lines.append(f"- q{index}: {query}")
        lines.append("")

    context_judge_lines = _context_judge_lines(results)
    if context_judge_lines:
        lines.extend(["", "## Context Judge", ""])
        lines.extend(context_judge_lines)

    context_assembly_lines = _context_assembly_lines(results)
    if context_assembly_lines:
        lines.extend(["", "## Context Assembly", ""])
        lines.extend(context_assembly_lines)

    parent_context_lines = _parent_context_lines(results)
    if parent_context_lines:
        lines.extend(["", "## Parent-Child Lite", ""])
        lines.extend(parent_context_lines)

    lines.extend(["", "## Retrieved Sources", ""])
    for result in results:
        lines.append(f"### {result.get('id')}")
        for doc in result.get("retrieved_docs", []):
            lines.append(
                "- #{rank} {file}, p.{page_start}-{page_end}, chunk_id={chunk_id}, rerank={rerank}, boost={boost}, action={action}, via={via}".format(
                    rank=doc.get("rank"),
                    file=doc.get("file_name"),
                    page_start=doc.get("page_start") or "?",
                    page_end=doc.get("page_end") or doc.get("page_start") or "?",
                    chunk_id=doc.get("chunk_id"),
                    rerank=_format_value(doc.get("rerank_score")),
                    boost=_format_value(doc.get("metadata_boost_score")),
                    action=doc.get("context_assembly_action") or "single_chunk",
                    via=", ".join(doc.get("retrieval_sources") or []),
                )
            )
        lines.append("")
    return "\n".join(lines)


def _failure_lines(results: List[Dict[str, Any]]) -> List[str]:
    lines = []
    for result in results:
        metrics = result.get("metrics", {})
        retrieval = metrics.get("retrieval", {})
        generation = metrics.get("generation", {})
        diagnostics = metrics.get("diagnostics", {})
        reasons = []
        if retrieval.get("hit_rate_at_k") == 0.0:
            reasons.append("no expected source hit")
        if generation.get("abstention_accuracy") == 0.0:
            reasons.append("abstention failed")
        if generation.get("numeric_accuracy") == 0.0:
            reasons.append("numeric mismatch")
        if generation.get("claim_recall") == 0.0:
            reasons.append("claim missing")
        missing = diagnostics.get("missing_expected_sources") or []
        if missing:
            reasons.append(f"missing expected sources {missing}")
        if reasons:
            lines.append(f"- `{result.get('id')}`: {', '.join(reasons)}")
    return lines


def _context_assembly_lines(results: List[Dict[str, Any]]) -> List[str]:
    lines = [
        "| ID | Docs Before | Docs After | Chars Before | Chars After | Reduction | Exact Drop | Near Drop | Noise Drop | Merged | Compressed | Truncated |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    has_context_assembly = False
    for result in results:
        debug = result.get("context_assembly") or {}
        if not debug:
            continue
        has_context_assembly = True
        lines.append(
            "| {id} | {before_docs} | {after_docs} | {before_chars} | {after_chars} | {reduction} | {exact} | {near} | {noise} | {merged} | {compressed} | {truncated} |".format(
                id=result.get("id"),
                before_docs=_format_value(debug.get("original_doc_count")),
                after_docs=_format_value(debug.get("final_doc_count")),
                before_chars=_format_value(debug.get("original_chars")),
                after_chars=_format_value(debug.get("final_chars")),
                reduction=_format_value(debug.get("char_reduction_ratio")),
                exact=_format_value(debug.get("exact_dedup_dropped")),
                near=_format_value(debug.get("near_dedup_dropped")),
                noise=_format_value(debug.get("noise_filter_dropped")),
                merged=_format_value(debug.get("adjacent_merged")),
                compressed=_format_value(debug.get("compressed_docs")),
                truncated=_format_value(debug.get("truncated")),
            )
        )
    return lines if has_context_assembly else []


def _parent_context_lines(results: List[Dict[str, Any]]) -> List[str]:
    lines = [
        "| ID | Enabled | Raw Hits | Context Docs | Expanded Hits | Expanded Chunks | Expanded Chars | Deduped Docs |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    has_parent_context = False
    for result in results:
        debug = result.get("parent_context") or {}
        if not debug:
            continue
        has_parent_context = True
        lines.append(
            "| {id} | {enabled} | {raw} | {docs} | {hits} | {chunks} | {chars} | {deduped} |".format(
                id=result.get("id"),
                enabled=_format_value(debug.get("enabled")),
                raw=_format_value(debug.get("raw_hit_count")),
                docs=_format_value(debug.get("final_context_doc_count")),
                hits=_format_value(debug.get("expanded_hit_count")),
                chunks=_format_value(debug.get("expanded_chunk_count")),
                chars=_format_value(debug.get("expanded_chars")),
                deduped=_format_value(debug.get("deduped_context_docs")),
            )
        )
    return lines if has_parent_context else []


def _context_judge_lines(results: List[Dict[str, Any]]) -> List[str]:
    lines = []
    for result in results:
        retrieval = result.get("metrics", {}).get("retrieval", {})
        chunk_judgments = retrieval.get("chunk_judgments") or []
        claim_coverage = retrieval.get("claim_coverage") or []
        number_coverage = retrieval.get("number_coverage") or []
        if not chunk_judgments and not claim_coverage and not number_coverage and not retrieval.get("context_judge_error"):
            continue

        lines.append(f"### {result.get('id')}")
        lines.append(f"- Context Precision: {_format_value(retrieval.get('context_precision'))}")
        lines.append(f"- Context Recall: {_format_value(retrieval.get('context_recall'))}")
        if retrieval.get("context_judge_cache_hit") is not None:
            lines.append(f"- Cache hit: {retrieval.get('context_judge_cache_hit')}")
        if retrieval.get("context_judge_error"):
            lines.append(f"- Error: {retrieval.get('context_judge_error')}")
        if retrieval.get("context_judge_reason"):
            lines.append(f"- Reason: {retrieval.get('context_judge_reason')}")

        if chunk_judgments:
            lines.append("")
            lines.append("| Rank | Relevant | Reason |")
            lines.append("| ---: | ---: | --- |")
            for item in chunk_judgments:
                lines.append(
                    "| {rank} | {relevant} | {reason} |".format(
                        rank=item.get("rank"),
                        relevant=item.get("relevant"),
                        reason=_escape_table_text(item.get("reason")),
                    )
                )
        if claim_coverage:
            lines.append("")
            lines.append("| Claim | Supported | Ranks |")
            lines.append("| --- | ---: | --- |")
            for item in claim_coverage:
                lines.append(
                    "| {claim} | {supported} | {ranks} |".format(
                        claim=_escape_table_text(item.get("claim")),
                        supported=item.get("supported"),
                        ranks=", ".join(str(rank) for rank in item.get("supporting_ranks") or []),
                    )
                )
        if number_coverage:
            lines.append("")
            lines.append("| Number | Supported | Ranks |")
            lines.append("| --- | ---: | --- |")
            for item in number_coverage:
                label = item.get("label") or ""
                value = item.get("value") or ""
                lines.append(
                    "| {number} | {supported} | {ranks} |".format(
                        number=_escape_table_text(f"{label}: {value}".strip(": ")),
                        supported=item.get("supported"),
                        ranks=", ".join(str(rank) for rank in item.get("supporting_ranks") or []),
                    )
                )
        lines.append("")
    return lines


def _escape_table_text(value: Any) -> str:
    return str(value or "").replace("|", "\\|").replace("\n", " ")


def _format_value(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)
