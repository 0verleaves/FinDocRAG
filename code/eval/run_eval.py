import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


EVAL_ROOT = Path(__file__).resolve().parent
CODE_ROOT = EVAL_ROOT.parent
PROJECT_ROOT = CODE_ROOT.parent
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(EVAL_ROOT))

from config import DEFAULT_CONFIG, RAGConfig
from judge import create_judge
from main import RecipeRAGSystem
from rag_modules.context_assembly import ContextAssemblyModule
from metrics import (
    aggregate_results,
    apply_context_judge_scores,
    apply_judge_scores,
    evaluate_case,
    serialize_doc,
)
from reporting import write_reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Run financial RAG evaluation.")
    parser.add_argument("--cases", required=True, help="JSONL evaluation case file.")
    parser.add_argument("--retrieval-only", action="store_true", help="Skip answer generation. Context judge can still run with --enable-judge.")
    parser.add_argument("--retrieval-mode", choices=["basic", "enhanced"], default="enhanced")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=None)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--enable-judge", action="store_true")
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--compare", default=None, help="Comma-separated experiments: basic,enhanced,enhanced_no_rerank.")
    parser.add_argument("--parser-mode", choices=["docling_no_ocr", "docling_ocr"], default=None)
    parser.add_argument("--limit", type=int, default=None, help="Limit PDF files when building/loading the eval index.")
    parser.add_argument("--offset", type=int, default=0, help="Skip this many PDF files when building/loading the eval index.")
    parser.add_argument("--file", dest="file_filter", default=None, help="Evaluate against one matching PDF path or file name.")
    parser.add_argument("--report-dir", default=str(CODE_ROOT / "eval_reports"))
    parser.add_argument("--no-stream", action="store_true", help="Accepted for CLI symmetry; eval always uses non-streaming.")
    args = parser.parse_args()

    cases = load_cases(Path(args.cases))
    if args.max_cases is not None:
        cases = cases[: args.max_cases]

    if args.compare:
        all_results = []
        comparison = {}
        for experiment in [item.strip() for item in args.compare.split(",") if item.strip()]:
            mode, rerank_enabled = parse_experiment(experiment)
            results, summary = run_eval(
                cases,
                retrieval_mode=mode,
                rerank_enabled=rerank_enabled,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
                retrieval_only=args.retrieval_only,
                enable_judge=args.enable_judge,
                judge_model=args.judge_model,
                parser_mode=args.parser_mode,
                limit=args.limit,
                offset=args.offset,
                file_filter=args.file_filter,
                experiment=experiment,
            )
            all_results.extend(results)
            comparison[experiment] = summary
            print_experiment_summary(experiment, summary)

        config_snapshot = {
            "cases": str(Path(args.cases)),
            "compare": args.compare,
            "top_k": args.top_k,
            "limit": args.limit,
            "offset": args.offset,
            "file_filter": args.file_filter,
            "retrieval_only": args.retrieval_only,
            "comparison": comparison,
        }
        summary = aggregate_results(all_results)
        summary["comparison"] = comparison
        json_path, md_path = write_reports(
            all_results,
            summary,
            config_snapshot,
            Path(args.report_dir),
            label="compare_eval",
        )
        print(f"JSON report: {json_path}")
        print(f"Markdown report: {md_path}")
        return

    rerank_enabled = False if args.no_rerank else None
    results, summary = run_eval(
        cases,
        retrieval_mode=args.retrieval_mode,
        rerank_enabled=rerank_enabled,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        retrieval_only=args.retrieval_only,
        enable_judge=args.enable_judge,
        judge_model=args.judge_model,
        parser_mode=args.parser_mode,
        limit=args.limit,
        offset=args.offset,
        file_filter=args.file_filter,
        experiment=args.retrieval_mode if not args.no_rerank else f"{args.retrieval_mode}_no_rerank",
    )
    print_experiment_summary("eval", summary)
    config_snapshot = {
        "cases": str(Path(args.cases)),
        "retrieval_mode": args.retrieval_mode,
        "top_k": args.top_k,
        "candidate_k": args.candidate_k,
        "limit": args.limit,
        "offset": args.offset,
        "file_filter": args.file_filter,
        "rerank_enabled": not args.no_rerank,
        "retrieval_only": args.retrieval_only,
        "enable_judge": args.enable_judge,
    }
    json_path, md_path = write_reports(results, summary, config_snapshot, Path(args.report_dir))
    print(f"JSON report: {json_path}")
    print(f"Markdown report: {md_path}")


def run_eval(
    cases: List[Dict[str, Any]],
    retrieval_mode: str,
    rerank_enabled: Optional[bool],
    top_k: int,
    candidate_k: Optional[int],
    retrieval_only: bool,
    enable_judge: bool,
    judge_model: Optional[str],
    parser_mode: Optional[str],
    limit: Optional[int],
    offset: int,
    file_filter: Optional[str],
    experiment: str,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    config = DEFAULT_CONFIG
    if candidate_k is not None:
        config = replace(config, retrieval_candidate_k=candidate_k)
    judge = None
    if enable_judge:
        judge = create_judge(True, model_name=judge_model or config.llm_model)

    rag_system = RecipeRAGSystem(
        config=config,
        require_api_key=not retrieval_only,
        limit=limit,
        offset=offset,
        file_filter=file_filter,
        parser_mode=parser_mode,
        retrieval_mode=retrieval_mode,
        rerank_enabled=rerank_enabled,
    )
    rag_system.initialize_system(include_generation=not retrieval_only, include_index=True)
    rag_system.build_knowledge_base(build_index=True)

    results = []
    for case in cases:
        print(f"\n[{experiment}] {case['id']}: {case['question']}")
        total_start = time.perf_counter()
        retrieval_start = time.perf_counter()
        final_docs = retrieve_docs(rag_system, case["question"], top_k=top_k)
        retrieval_latency_ms = elapsed_ms(retrieval_start)
        debug = dict(rag_system.retrieval_module.last_debug or {})
        context_docs = rag_system.data_module.get_parent_documents(final_docs)
        debug["parent_context"] = rag_system.data_module.last_parent_context_debug
        assembled_context_docs = context_docs

        answer = None
        generation_latency_ms = 0.0
        if not retrieval_only:
            generation_start = time.perf_counter()
            answer = rag_system.generation_module.generate_answer(case["question"], context_docs)
            generation_latency_ms = elapsed_ms(generation_start)
            assembled_context_docs = rag_system.generation_module.last_context_docs or context_docs
            debug["context_assembly"] = rag_system.generation_module.last_context_debug
        else:
            assembler = ContextAssemblyModule(rag_system._create_context_assembly_config())
            assembly_result = assembler.assemble(case["question"], context_docs)
            assembled_context_docs = assembly_result.docs
            debug["context_assembly"] = assembly_result.debug

        metrics = evaluate_case(
            case,
            final_docs,
            debug,
            answer=answer,
            generation_docs=assembled_context_docs,
            top_k=top_k,
            retrieval_latency_ms=retrieval_latency_ms,
            generation_latency_ms=generation_latency_ms,
            total_latency_ms=elapsed_ms(total_start),
        )
        if judge:
            judge_call_count = 0
            try:
                context_judge_scores = judge.evaluate_context_quality(case, assembled_context_docs, top_k=top_k)
                judge_call_count += 0 if context_judge_scores.get("cache_hit") else 1
            except Exception as exc:
                context_judge_scores = {
                    "error": str(exc),
                    "context_precision": None,
                    "context_recall": None,
                    "chunk_judgments": [],
                    "claim_coverage": [],
                    "number_coverage": [],
                }
                judge_call_count += 1
            metrics = apply_context_judge_scores(metrics, context_judge_scores)

        if judge and answer is not None:
            try:
                judge_scores = judge.evaluate(case["question"], assembled_context_docs, answer)
                judge_call_count += 1
            except Exception as exc:
                judge_scores = {"error": str(exc), "faithfulness": "skipped", "answer_relevance": "skipped"}
            metrics = apply_judge_scores(metrics, judge_scores)
        if judge:
            metrics["system"]["judge_llm_api_calls"] = judge_call_count

        result = {
            "id": case["id"],
            "experiment": experiment,
            "question": case["question"],
            "answerable": case.get("answerable", True),
            "task_type": case.get("task_type"),
            "answer": answer,
            "metrics": metrics,
            "query_plan": debug.get("query_plan"),
            "retrieved_docs": [serialize_doc(doc, rank) for rank, doc in enumerate(assembled_context_docs[:top_k], 1)],
            "debug_counts": debug_counts(debug),
            "parent_context": debug.get("parent_context"),
            "context_assembly": debug.get("context_assembly"),
        }
        results.append(result)
        print_case_summary(result)

    return results, aggregate_results(results)


def retrieve_docs(rag_system: RecipeRAGSystem, question: str, top_k: int):
    if rag_system.config.retrieval_mode == "basic":
        return rag_system.retrieval_module.hybrid_search(question, top_k=top_k)
    return rag_system.retrieval_module.enhanced_search(question, top_k=top_k)


def load_cases(path: Path) -> List[Dict[str, Any]]:
    cases = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        case = json.loads(line)
        if not case.get("id") or not case.get("question"):
            raise ValueError(f"Invalid case at {path}:{line_number}")
        cases.append(case)
    return cases


def parse_experiment(experiment: str) -> Tuple[str, Optional[bool]]:
    if experiment == "basic":
        return "basic", None
    if experiment == "enhanced":
        return "enhanced", None
    if experiment == "enhanced_no_rerank":
        return "enhanced", False
    raise ValueError(f"Unknown experiment: {experiment}")


def debug_counts(debug: Dict[str, Any]) -> Dict[str, int]:
    return {
        key: len(debug.get(key) or [])
        for key in [
            "dense_candidates",
            "bm25_candidates",
            "rrf_candidates",
            "filtered_candidates",
            "rerank_candidates",
            "final_docs",
        ]
    }


def print_case_summary(result: Dict[str, Any]) -> None:
    retrieval = result["metrics"]["retrieval"]
    generation = result["metrics"]["generation"]
    print(
        "  Hit@K={hit} Recall@K={recall} ContextPrecision={context_precision} ContextRecall={context_recall} MRR@K={mrr} ClaimRecall={claim} Abstention={abstention}".format(
            hit=format_value(retrieval.get("hit_rate_at_k")),
            recall=format_value(retrieval.get("recall_at_k")),
            context_precision=format_value(retrieval.get("context_precision")),
            context_recall=format_value(retrieval.get("context_recall")),
            mrr=format_value(retrieval.get("mrr_at_k")),
            claim=format_value(generation.get("claim_recall")),
            abstention=format_value(generation.get("abstention_accuracy")),
        )
    )


def print_experiment_summary(name: str, summary: Dict[str, Any]) -> None:
    print(f"\n{name} summary:")
    for key in [
        "retrieval.hit_rate_at_k",
        "retrieval.precision_at_k",
        "retrieval.recall_at_k",
        "retrieval.context_precision",
        "retrieval.context_recall",
        "retrieval.mrr_at_k",
        "retrieval.ndcg_at_k",
        "generation.claim_recall",
        "generation.numeric_accuracy",
        "generation.abstention_accuracy",
        "system.total_latency_ms",
    ]:
        print(f"  {key}: {format_value(summary.get(key))}")


def format_value(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000


if __name__ == "__main__":
    main()
