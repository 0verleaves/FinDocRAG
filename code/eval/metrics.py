import math
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple

from langchain_core.documents import Document


ABSTENTION_DEFAULTS = [
    "根据当前知识库无法确定",
    "无法确定",
    "没有在知识库中找到",
    "参考资料不足",
]


def evaluate_case(
    case: Dict[str, Any],
    final_docs: List[Document],
    debug: Dict[str, Any],
    answer: Optional[str] = None,
    generation_docs: Optional[List[Document]] = None,
    top_k: int = 5,
    retrieval_latency_ms: float = 0.0,
    generation_latency_ms: float = 0.0,
    total_latency_ms: float = 0.0,
) -> Dict[str, Any]:
    retrieval = retrieval_metrics(case, final_docs, top_k=top_k)
    generation = generation_metrics(case, answer, generation_docs or final_docs)
    diagnostics = diagnostic_metrics(case, final_docs, debug, top_k=top_k)
    system = system_metrics(
        debug,
        answer=answer,
        retrieval_latency_ms=retrieval_latency_ms,
        generation_latency_ms=generation_latency_ms,
        total_latency_ms=total_latency_ms,
    )
    return {
        "retrieval": retrieval,
        "generation": generation,
        "diagnostics": diagnostics,
        "system": system,
    }


def retrieval_metrics(case: Dict[str, Any], docs: List[Document], top_k: int = 5) -> Dict[str, Any]:
    expected_sources = case.get("expected_sources") or []
    ranked_docs = docs[:top_k]
    source_groups = _source_groups(expected_sources)
    index_to_group = _index_to_group(source_groups)

    if not expected_sources:
        return {
            "hit_rate_at_k": None,
            "precision_at_k": None,
            "recall_at_k": None,
            "context_precision": None,
            "context_recall": None,
            "f1_at_k": None,
            "mrr_at_k": None,
            "ndcg_at_k": None,
            "map_at_k": None,
            "matched_expected_sources": [],
        }

    relevance_items = [_doc_relevance(doc, expected_sources, index_to_group) for doc in ranked_docs]
    relevance_scores = [item[0] for item in relevance_items]
    matched_by_rank = [item[1] for item in relevance_items]
    unique_relevance_scores = _unique_relevance_by_rank(matched_by_rank, source_groups, expected_sources)
    matched_expected = sorted({index for indexes in matched_by_rank for index in indexes})
    relevant_doc_count = sum(1 for score in relevance_scores if score > 0)

    precision = relevant_doc_count / top_k if top_k else 0.0
    recall = len(matched_expected) / len(source_groups)
    f1 = _safe_f1(precision, recall)
    first_rank = next((rank for rank, score in enumerate(relevance_scores, 1) if score > 0), None)
    mrr = 1.0 / first_rank if first_rank else 0.0
    ndcg = _ndcg(unique_relevance_scores, source_groups, expected_sources, top_k)
    mean_ap = _average_precision(matched_by_rank, len(source_groups), top_k)

    return {
        "hit_rate_at_k": 1.0 if relevant_doc_count else 0.0,
        "precision_at_k": precision,
        "recall_at_k": recall,
        "context_precision": None,
        "context_recall": None,
        "f1_at_k": f1,
        "mrr_at_k": mrr,
        "ndcg_at_k": ndcg,
        "map_at_k": mean_ap,
        "matched_expected_sources": matched_expected,
    }


def generation_metrics(
    case: Dict[str, Any],
    answer: Optional[str],
    docs: List[Document],
) -> Dict[str, Any]:
    if answer is None:
        return {
            "claim_recall": None,
            "numeric_accuracy": None,
            "citation_attribution_accuracy": None,
            "abstention_accuracy": None,
            "faithfulness": "skipped",
            "answer_relevance": "skipped",
        }

    claim_recall = _claim_recall(answer, case.get("expected_claims") or [])
    numeric_accuracy = _numeric_accuracy(answer, case.get("expected_numbers") or [])
    citation_accuracy = _citation_attribution_accuracy(answer, docs, case.get("expected_sources") or [])
    abstention_accuracy = _abstention_accuracy(answer, case)
    return {
        "claim_recall": claim_recall,
        "numeric_accuracy": numeric_accuracy,
        "citation_attribution_accuracy": citation_accuracy,
        "abstention_accuracy": abstention_accuracy,
        "faithfulness": "skipped",
        "answer_relevance": "skipped",
    }


def apply_judge_scores(metrics: Dict[str, Any], judge_scores: Dict[str, Any]) -> Dict[str, Any]:
    metrics = dict(metrics)
    generation = dict(metrics.get("generation") or {})
    generation["faithfulness"] = judge_scores.get("faithfulness", "skipped")
    generation["answer_relevance"] = judge_scores.get("answer_relevance", "skipped")
    generation["judge_error"] = judge_scores.get("error")
    metrics["generation"] = generation
    return metrics


def apply_context_judge_scores(metrics: Dict[str, Any], judge_scores: Dict[str, Any]) -> Dict[str, Any]:
    metrics = dict(metrics)
    retrieval = dict(metrics.get("retrieval") or {})
    retrieval["context_precision"] = judge_scores.get("context_precision")
    retrieval["context_recall"] = judge_scores.get("context_recall")
    retrieval["context_judge_error"] = judge_scores.get("error")
    retrieval["context_judge_reason"] = judge_scores.get("reason")
    retrieval["context_judge_cache_hit"] = judge_scores.get("cache_hit")
    retrieval["chunk_judgments"] = judge_scores.get("chunk_judgments") or []
    retrieval["claim_coverage"] = judge_scores.get("claim_coverage") or []
    retrieval["number_coverage"] = judge_scores.get("number_coverage") or []
    metrics["retrieval"] = retrieval
    return metrics


def diagnostic_metrics(
    case: Dict[str, Any],
    final_docs: List[Document],
    debug: Dict[str, Any],
    top_k: int,
) -> Dict[str, Any]:
    expected_sources = case.get("expected_sources") or []
    source_groups = _source_groups(expected_sources)
    missing_expected = []
    for group_index, group in enumerate(source_groups):
        if not any(
            source_matches(doc.metadata, expected_sources[source_index])
            for doc in final_docs[:top_k]
            for source_index in group
        ):
            missing_expected.append(group_index)

    wrong_page_hits = [
        _doc_summary(doc)
        for doc in final_docs[:top_k]
        if _same_file_as_expected(doc, expected_sources)
        and not any(source_matches(doc.metadata, expected) for expected in expected_sources)
    ]
    noise_count = sum(1 for doc in final_docs[:top_k] if doc.metadata.get("filter_reason"))
    context_truncated = any("已按上下文长度截断" in doc.page_content for doc in final_docs[:top_k])
    return {
        "noise_rate_at_k": noise_count / top_k if top_k else 0.0,
        "rerank_lift": _rerank_lift(expected_sources, debug),
        "missing_expected_sources": missing_expected,
        "wrong_page_hits": wrong_page_hits,
        "context_truncation_flag": context_truncated,
    }


def system_metrics(
    debug: Dict[str, Any],
    answer: Optional[str],
    retrieval_latency_ms: float,
    generation_latency_ms: float,
    total_latency_ms: float,
) -> Dict[str, Any]:
    expanded_queries = debug.get("expanded_queries") or []
    rerank_candidates = debug.get("rerank_candidates") or []
    rerank_enabled = bool(debug.get("rerank_enabled"))
    return {
        "retrieval_latency_ms": round(retrieval_latency_ms, 2),
        "generation_latency_ms": round(generation_latency_ms, 2),
        "total_latency_ms": round(total_latency_ms, 2),
        "embedding_api_calls": max(len(expanded_queries), 1) if debug else 0,
        "rerank_api_calls": 1 if rerank_enabled and rerank_candidates else 0,
        "llm_api_calls": 1 if answer is not None else 0,
        "rewrite_query_count": len(expanded_queries) if expanded_queries else 0,
        "context_original_chars": (debug.get("context_assembly") or {}).get("original_chars"),
        "context_final_chars": (debug.get("context_assembly") or {}).get("final_chars"),
        "context_char_reduction_ratio": (debug.get("context_assembly") or {}).get("char_reduction_ratio"),
        "context_exact_dedup_dropped": (debug.get("context_assembly") or {}).get("exact_dedup_dropped"),
        "context_near_dedup_dropped": (debug.get("context_assembly") or {}).get("near_dedup_dropped"),
        "context_noise_filter_dropped": (debug.get("context_assembly") or {}).get("noise_filter_dropped"),
        "context_adjacent_merged": (debug.get("context_assembly") or {}).get("adjacent_merged"),
        "context_compressed_docs": (debug.get("context_assembly") or {}).get("compressed_docs"),
        "context_truncated": 1 if (debug.get("context_assembly") or {}).get("truncated") else 0,
        "parent_context_enabled": 1 if (debug.get("parent_context") or {}).get("enabled") else 0,
        "parent_context_raw_hit_count": (debug.get("parent_context") or {}).get("raw_hit_count"),
        "parent_context_final_doc_count": (debug.get("parent_context") or {}).get("final_context_doc_count"),
        "parent_context_expanded_hit_count": (debug.get("parent_context") or {}).get("expanded_hit_count"),
        "parent_context_expanded_chunk_count": (debug.get("parent_context") or {}).get("expanded_chunk_count"),
        "parent_context_expanded_chars": (debug.get("parent_context") or {}).get("expanded_chars"),
    }


def aggregate_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    metric_paths = [
        ("retrieval", "hit_rate_at_k"),
        ("retrieval", "precision_at_k"),
        ("retrieval", "recall_at_k"),
        ("retrieval", "context_precision"),
        ("retrieval", "context_recall"),
        ("retrieval", "f1_at_k"),
        ("retrieval", "mrr_at_k"),
        ("retrieval", "ndcg_at_k"),
        ("retrieval", "map_at_k"),
        ("generation", "claim_recall"),
        ("generation", "numeric_accuracy"),
        ("generation", "citation_attribution_accuracy"),
        ("generation", "abstention_accuracy"),
        ("diagnostics", "noise_rate_at_k"),
        ("system", "retrieval_latency_ms"),
        ("system", "generation_latency_ms"),
        ("system", "total_latency_ms"),
        ("system", "embedding_api_calls"),
        ("system", "rerank_api_calls"),
        ("system", "llm_api_calls"),
        ("system", "judge_llm_api_calls"),
        ("system", "rewrite_query_count"),
        ("system", "context_original_chars"),
        ("system", "context_final_chars"),
        ("system", "context_char_reduction_ratio"),
        ("system", "context_exact_dedup_dropped"),
        ("system", "context_near_dedup_dropped"),
        ("system", "context_noise_filter_dropped"),
        ("system", "context_adjacent_merged"),
        ("system", "context_compressed_docs"),
        ("system", "context_truncated"),
        ("system", "parent_context_enabled"),
        ("system", "parent_context_raw_hit_count"),
        ("system", "parent_context_final_doc_count"),
        ("system", "parent_context_expanded_hit_count"),
        ("system", "parent_context_expanded_chunk_count"),
        ("system", "parent_context_expanded_chars"),
    ]
    summary: Dict[str, Any] = {"case_count": len(results)}
    for section, metric_name in metric_paths:
        values = [
            result["metrics"].get(section, {}).get(metric_name)
            for result in results
            if isinstance(result.get("metrics", {}).get(section, {}).get(metric_name), (int, float))
        ]
        summary[f"{section}.{metric_name}"] = _mean(values)
    return summary


def source_matches(metadata: Dict[str, Any], expected: Dict[str, Any]) -> bool:
    expected_file = expected.get("file_name")
    if expected_file and metadata.get("file_name") != expected_file:
        return False

    expected_chunk = expected.get("chunk_id")
    if expected_chunk and metadata.get("chunk_id") != expected_chunk:
        return False

    exp_start = expected.get("page_start")
    exp_end = expected.get("page_end") or exp_start
    if exp_start is None and exp_end is None:
        return True

    doc_start = metadata.get("page_start")
    doc_end = metadata.get("page_end") or doc_start
    if doc_start is None and doc_end is None:
        return False

    return _ranges_overlap(int(doc_start), int(doc_end), int(exp_start), int(exp_end))


def serialize_doc(doc: Document, rank: int) -> Dict[str, Any]:
    metadata = doc.metadata
    return {
        "rank": rank,
        "file_name": metadata.get("file_name"),
        "page_start": metadata.get("page_start"),
        "page_end": metadata.get("page_end"),
        "doc_type": metadata.get("doc_type"),
        "chunk_id": metadata.get("chunk_id"),
        "rrf_score": metadata.get("rrf_score"),
        "combined_score": metadata.get("combined_score"),
        "rerank_score": metadata.get("rerank_score"),
        "rerank_combined_score": metadata.get("rerank_combined_score"),
        "metadata_boost_score": metadata.get("metadata_boost_score"),
        "retrieval_sources": metadata.get("retrieval_sources"),
        "filter_reason": metadata.get("filter_reason"),
        "headings": metadata.get("headings"),
        "context_assembly_action": metadata.get("context_assembly_action"),
        "context_compressed": metadata.get("context_compressed"),
        "merged_chunk_ids": metadata.get("merged_chunk_ids"),
        "snippet": " ".join(doc.page_content.split())[:320],
    }


def _doc_relevance(
    doc: Document,
    expected_sources: List[Dict[str, Any]],
    index_to_group: Dict[int, int],
) -> Tuple[float, List[int]]:
    score = 0.0
    matched = []
    for index, expected in enumerate(expected_sources):
        if source_matches(doc.metadata, expected):
            matched.append(index_to_group[index])
            score = max(score, float(expected.get("weight", 1)))
    return score, sorted(set(matched))


def _ndcg(
    relevance_scores: List[float],
    source_groups: List[List[int]],
    expected_sources: List[Dict[str, Any]],
    top_k: int,
) -> float:
    dcg = sum((2**rel - 1) / math.log2(rank + 1) for rank, rel in enumerate(relevance_scores, 1))
    ideal_scores = sorted(
        (
            max(float(expected_sources[index].get("weight", 1)) for index in group)
            for group in source_groups
        ),
        reverse=True,
    )[:top_k]
    idcg = sum((2**rel - 1) / math.log2(rank + 1) for rank, rel in enumerate(ideal_scores, 1))
    return dcg / idcg if idcg else 0.0


def _unique_relevance_by_rank(
    matched_by_rank: List[List[int]],
    source_groups: List[List[int]],
    expected_sources: List[Dict[str, Any]],
) -> List[float]:
    seen = set()
    scores = []
    group_scores = [
        max(float(expected_sources[index].get("weight", 1)) for index in group)
        for group in source_groups
    ]
    for matched_groups in matched_by_rank:
        new_groups = [index for index in matched_groups if index not in seen]
        if not new_groups:
            scores.append(0.0)
            continue
        best_group = max(new_groups, key=lambda index: group_scores[index])
        seen.add(best_group)
        scores.append(group_scores[best_group])
    return scores


def _source_groups(expected_sources: List[Dict[str, Any]]) -> List[List[int]]:
    groups: List[List[int]] = []
    named_groups: Dict[str, int] = {}
    for index, expected in enumerate(expected_sources):
        group_name = expected.get("group")
        if not group_name:
            groups.append([index])
            continue
        if group_name not in named_groups:
            named_groups[group_name] = len(groups)
            groups.append([])
        groups[named_groups[group_name]].append(index)
    return groups


def _index_to_group(source_groups: List[List[int]]) -> Dict[int, int]:
    mapping = {}
    for group_index, group in enumerate(source_groups):
        for source_index in group:
            mapping[source_index] = group_index
    return mapping


def _average_precision(matched_by_rank: List[List[int]], total_relevant: int, top_k: int) -> float:
    if not total_relevant:
        return 0.0
    seen = set()
    precision_sum = 0.0
    for rank, matched_indexes in enumerate(matched_by_rank[:top_k], 1):
        new_matches = [index for index in matched_indexes if index not in seen]
        if not new_matches:
            continue
        seen.update(new_matches)
        precision_sum += len(seen) / rank
    return precision_sum / total_relevant


def _claim_recall(answer: str, expected_claims: List[str]) -> Optional[float]:
    if not expected_claims:
        return None
    answer_text = _normalize_text(answer)
    hits = sum(1 for claim in expected_claims if _claim_matches(answer_text, claim))
    return hits / len(expected_claims)


def _numeric_accuracy(answer: str, expected_numbers: List[Dict[str, Any]]) -> Optional[float]:
    if not expected_numbers:
        return None
    normalized_answer = _normalize_number_text(answer)
    hits = 0
    for item in expected_numbers:
        candidates = [item.get("value", "")] + list(item.get("aliases") or [])
        if any(_normalize_number_text(candidate) in normalized_answer for candidate in candidates if candidate):
            hits += 1
    return hits / len(expected_numbers)


def _citation_attribution_accuracy(
    answer: str,
    docs: List[Document],
    expected_sources: List[Dict[str, Any]],
) -> Optional[float]:
    citation_ids = [int(item) for item in re.findall(r"\[(\d+)\]", answer)]
    if not citation_ids:
        return 0.0 if expected_sources else None
    valid = 0
    checked = 0
    for citation_id in citation_ids:
        if citation_id < 1 or citation_id > len(docs):
            checked += 1
            continue
        checked += 1
        doc = docs[citation_id - 1]
        if any(source_matches(doc.metadata, expected) for expected in expected_sources):
            valid += 1
    return valid / checked if checked else None


def _abstention_accuracy(answer: str, case: Dict[str, Any]) -> Optional[float]:
    if case.get("answerable", True):
        return None
    phrases = case.get("expected_abstention_phrases") or ABSTENTION_DEFAULTS
    must_not = case.get("must_not_claim") or []
    has_abstention = any(phrase in answer for phrase in phrases)
    violates = any(claim in answer for claim in must_not)
    return 1.0 if has_abstention and not violates else 0.0


def _rerank_lift(expected_sources: List[Dict[str, Any]], debug: Dict[str, Any]) -> Optional[float]:
    if not expected_sources or not debug.get("rerank_candidates"):
        return None
    before_rank = _first_relevant_rank(debug.get("rrf_candidates") or [], expected_sources)
    after_rank = _first_relevant_rank(debug.get("final_docs") or [], expected_sources)
    if before_rank is None or after_rank is None:
        return None
    return float(before_rank - after_rank)


def _first_relevant_rank(docs: Iterable[Document], expected_sources: List[Dict[str, Any]]) -> Optional[int]:
    for rank, doc in enumerate(docs, 1):
        if any(source_matches(doc.metadata, expected) for expected in expected_sources):
            return rank
    return None


def _same_file_as_expected(doc: Document, expected_sources: List[Dict[str, Any]]) -> bool:
    file_name = doc.metadata.get("file_name")
    return bool(file_name) and any(file_name == expected.get("file_name") for expected in expected_sources)


def _doc_summary(doc: Document) -> Dict[str, Any]:
    return {
        "file_name": doc.metadata.get("file_name"),
        "page_start": doc.metadata.get("page_start"),
        "page_end": doc.metadata.get("page_end"),
        "chunk_id": doc.metadata.get("chunk_id"),
    }


def _safe_f1(precision: float, recall: float) -> float:
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def _mean(values: List[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def _ranges_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    return start_a <= end_b and start_b <= end_a


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", "", text or "").replace("％", "%")


def _normalize_number_text(text: str) -> str:
    text = _normalize_text(text)
    return text.replace(",", "").replace("，", "")


def _claim_matches(normalized_answer: str, claim: str) -> bool:
    normalized_claim = _normalize_text(claim)
    if normalized_claim in normalized_answer:
        return True

    claim_numbers = _extract_financial_tokens(claim)
    if not claim_numbers:
        return False
    normalized_answer_numbers = _normalize_number_text(normalized_answer)
    return all(_normalize_number_text(token) in normalized_answer_numbers for token in claim_numbers)


def _extract_financial_tokens(text: str) -> List[str]:
    return re.findall(r"-?\d[\d,，]*(?:\.\d+)?%?|[12]\d{3}年", text or "")
