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
from checkpointing import (
    CheckpointStore,
    checkpoint_stats,
    completed_results,
    latest_records_by_key,
    make_run_id,
    stable_hash,
    utc_timestamp,
)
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
    parser.add_argument("--retrieval-mode", choices=["dense_only", "basic", "enhanced"], default="enhanced")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=None)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--enable-judge", action="store_true")
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--judge-provider", choices=["moonshot", "deepseek"], default=None)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument(
        "--compare",
        default=None,
        help="Comma-separated experiments: dense_only, basic, enhanced, enhanced_no_rerank, full_rag.",
    )
    parser.add_argument("--parser-mode", choices=["docling_no_ocr", "docling_ocr"], default=None)
    parser.add_argument("--llm-provider", choices=["moonshot", "deepseek"], default=None)
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--llm-base-url", default=None)
    parser.add_argument("--llm-api-key-file", default=None)
    parser.add_argument("--llm-thinking", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--report-dir", default=str(CODE_ROOT / "eval_reports"))
    parser.add_argument("--checkpoint-dir", default=str(CODE_ROOT / "eval_checkpoints"))
    parser.add_argument("--run-id", default=None, help="Stable run id for checkpoint/resume.")
    parser.add_argument("--resume", action="store_true", help="Resume from an existing checkpoint with the same --run-id.")
    parser.add_argument("--case-start", type=int, default=None, help="Start case offset, inclusive.")
    parser.add_argument("--case-end", type=int, default=None, help="End case offset, exclusive.")
    parser.add_argument("--case-ids", default=None, help="Comma-separated case ids to evaluate.")
    parser.add_argument("--partial-report", action="store_true", help="Write a partial report from checkpoint and exit.")
    parser.add_argument("--continue-on-error", action="store_true", help="Record a failed case and continue on non-rate-limit errors.")
    parser.add_argument("--allow-config-mismatch", action="store_true", help="Allow --resume with a different config hash.")
    parser.add_argument("--stop-on-rate-limit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-stream", action="store_true", help="Accepted for CLI symmetry; eval always uses non-streaming.")
    args = parser.parse_args()

    all_cases = load_cases(Path(args.cases))
    all_cases = select_case_ids(all_cases, case_ids=args.case_ids)
    if args.max_cases is not None:
        all_cases = all_cases[: args.max_cases]
    cases = select_case_range(all_cases, case_start=args.case_start, case_end=args.case_end)
    run_id = args.run_id or make_run_id("eval")
    experiments = [args.retrieval_mode if not args.no_rerank else f"{args.retrieval_mode}_no_rerank"]
    if args.compare:
        experiments = [item.strip() for item in args.compare.split(",") if item.strip()]
    base_config = build_eval_base_config(args)
    config_snapshot = build_config_snapshot(args, experiments, run_id, base_config)
    config_hash = stable_hash(build_checkpoint_config(args, experiments, all_cases, base_config))
    checkpoint = CheckpointStore(
        Path(args.checkpoint_dir),
        run_id,
        config_hash,
        allow_config_mismatch=args.allow_config_mismatch,
    )
    checkpoint_records = checkpoint.load_records() if args.resume or checkpoint.path.exists() else []
    existing_by_key = latest_records_by_key(checkpoint_records)
    expected_total = len(all_cases) * len(experiments)
    if args.partial_report:
        write_partial_report(checkpoint, config_snapshot, Path(args.report_dir), expected_total)
        return

    try:
        if args.compare:
            all_results = []
            comparison = {}
            for experiment in experiments:
                mode, rerank_enabled = parse_experiment(experiment)
                experiment_profile = experiment
                results, summary = run_eval(
                    cases,
                    retrieval_mode=mode,
                    rerank_enabled=rerank_enabled,
                    top_k=args.top_k,
                    candidate_k=args.candidate_k,
                    retrieval_only=args.retrieval_only,
                    enable_judge=args.enable_judge,
                    judge_model=args.judge_model,
                    judge_provider=args.judge_provider,
                    parser_mode=args.parser_mode,
                    experiment=experiment_profile,
                    base_config=base_config,
                    checkpoint=checkpoint,
                    existing_by_key=existing_by_key,
                    continue_on_error=args.continue_on_error,
                    stop_on_rate_limit=args.stop_on_rate_limit,
                )
                all_results.extend(results)
                comparison[experiment] = summary
                print_experiment_summary(experiment, summary)

            checkpoint_records = checkpoint.load_records()
            report_results = completed_results(checkpoint_records)
            summary = aggregate_results(report_results)
            summary["comparison"] = aggregate_by_experiment(report_results, experiments)
            stats = checkpoint_stats(checkpoint_records, expected_total=expected_total)
            summary.update(stats)
            config_snapshot["report_status"] = report_status(stats)
            json_path, md_path = write_reports(
                report_results,
                summary,
                config_snapshot,
                Path(args.report_dir),
                label="compare_eval",
            )
            print(f"JSON report: {json_path}")
            print(f"Markdown report: {md_path}")
            return

        rerank_enabled = False if args.no_rerank else None
        single_experiment = experiments[0]
        results, summary = run_eval(
            cases,
            retrieval_mode=args.retrieval_mode,
            rerank_enabled=rerank_enabled,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            retrieval_only=args.retrieval_only,
            enable_judge=args.enable_judge,
            judge_model=args.judge_model,
            judge_provider=args.judge_provider,
            parser_mode=args.parser_mode,
            experiment=single_experiment,
            base_config=base_config,
            checkpoint=checkpoint,
            existing_by_key=existing_by_key,
            continue_on_error=args.continue_on_error,
            stop_on_rate_limit=args.stop_on_rate_limit,
        )
        print_experiment_summary("eval", summary)
        checkpoint_records = checkpoint.load_records()
        report_results = completed_results(checkpoint_records)
        summary = aggregate_results(report_results)
        stats = checkpoint_stats(checkpoint_records, expected_total=expected_total)
        summary.update(stats)
        config_snapshot["report_status"] = report_status(stats)
        json_path, md_path = write_reports(report_results, summary, config_snapshot, Path(args.report_dir))
        print(f"JSON report: {json_path}")
        print(f"Markdown report: {md_path}")
    except (KeyboardInterrupt, EvaluationStopped) as exc:
        print(f"\nEvaluation interrupted: {exc}")
        write_partial_report(checkpoint, config_snapshot, Path(args.report_dir), expected_total)
        if isinstance(exc, EvaluationStopped):
            raise SystemExit(exc.exit_code)
        raise SystemExit(130)
    except Exception:
        write_partial_report(checkpoint, config_snapshot, Path(args.report_dir), expected_total)
        raise


class EvaluationStopped(Exception):
    def __init__(self, message: str, exit_code: int = 2):
        super().__init__(message)
        self.exit_code = exit_code


def write_partial_report(
    checkpoint: CheckpointStore,
    config_snapshot: Dict[str, Any],
    report_dir: Path,
    expected_total: int,
) -> None:
    records = checkpoint.load_records()
    results = completed_results(records)
    summary = aggregate_results(results)
    experiments = [
        item.strip()
        for item in str(config_snapshot.get("compare") or "").split(",")
        if item.strip()
    ]
    if experiments:
        summary["comparison"] = aggregate_by_experiment(results, experiments)
    summary.update(checkpoint_stats(records, expected_total=expected_total))
    config_snapshot = dict(config_snapshot)
    config_snapshot["report_status"] = "partial"
    json_path, md_path = write_reports(
        results,
        summary,
        config_snapshot,
        report_dir,
        label="partial_eval",
    )
    print(f"Partial JSON report: {json_path}")
    print(f"Partial Markdown report: {md_path}")


def aggregate_by_experiment(results: List[Dict[str, Any]], experiments: List[str]) -> Dict[str, Dict[str, Any]]:
    comparison = {}
    for experiment in experiments:
        experiment_results = [result for result in results if result.get("experiment") == experiment]
        comparison[experiment] = aggregate_results(experiment_results)
    return comparison


def report_status(stats: Dict[str, Any]) -> str:
    if stats.get("checkpoint_pending", 0) or stats.get("checkpoint_failed", 0):
        return "partial"
    return "complete"


def build_eval_base_config(args: argparse.Namespace) -> RAGConfig:
    updates = {}
    if args.llm_provider:
        updates["llm_provider"] = args.llm_provider
        if args.llm_provider == "deepseek" and args.llm_model is None:
            updates["llm_model"] = "deepseek-v4-flash"
        if args.llm_provider == "deepseek" and args.llm_base_url is None:
            updates["llm_base_url"] = "https://api.deepseek.com"
        if args.llm_provider == "deepseek" and args.llm_api_key_file is None:
            updates["llm_api_key_file"] = str(CODE_ROOT / "deepseek_api_key.txt")
    if args.llm_model:
        updates["llm_model"] = args.llm_model
    if args.llm_base_url:
        updates["llm_base_url"] = args.llm_base_url
    if args.llm_api_key_file:
        updates["llm_api_key_file"] = args.llm_api_key_file
    if args.llm_thinking is not None:
        updates["llm_thinking_enabled"] = args.llm_thinking
    return replace(DEFAULT_CONFIG, **updates) if updates else DEFAULT_CONFIG


def resolve_judge_config(provider: str, model_name: str, config: RAGConfig) -> Dict[str, Any]:
    if provider == "moonshot":
        return {
            "provider": "moonshot",
            "model_name": model_name if model_name != "deepseek-v4-flash" else DEFAULT_CONFIG.llm_model,
            "base_url": "https://api.moonshot.cn/v1",
            "api_key_file": str(CODE_ROOT / "api_key.txt"),
            "thinking_enabled": False,
            "timeout_seconds": config.llm_timeout_seconds,
            "max_retries": config.llm_max_retries,
        }
    if provider == "deepseek":
        return {
            "provider": "deepseek",
            "model_name": model_name if model_name != DEFAULT_CONFIG.llm_model else "deepseek-v4-flash",
            "base_url": "https://api.deepseek.com",
            "api_key_file": str(CODE_ROOT / "deepseek_api_key.txt"),
            "thinking_enabled": config.llm_thinking_enabled,
            "timeout_seconds": config.llm_timeout_seconds,
            "max_retries": config.llm_max_retries,
        }
    raise ValueError(f"Unsupported judge provider: {provider}")


def build_config_snapshot(
    args: argparse.Namespace,
    experiments: List[str],
    run_id: str,
    base_config: RAGConfig,
) -> Dict[str, Any]:
    config_snapshot = {
        "run_id": run_id,
        "report_status": "complete",
        "cases": str(Path(args.cases)),
        "compare": args.compare,
        "retrieval_mode": args.retrieval_mode if not args.compare else None,
        "top_k": args.top_k,
        "candidate_k": args.candidate_k,
        "retrieval_only": args.retrieval_only,
        "enable_judge": args.enable_judge,
        "judge_model": args.judge_model,
        "judge_provider": args.judge_provider or base_config.llm_provider,
        "llm_provider": base_config.llm_provider,
        "llm_model": base_config.llm_model,
        "llm_base_url": base_config.llm_base_url,
        "llm_thinking_enabled": base_config.llm_thinking_enabled,
        "max_cases": args.max_cases,
        "case_start": args.case_start,
        "case_end": args.case_end,
        "case_ids": args.case_ids,
        "checkpoint_dir": args.checkpoint_dir,
        "experiment_configs": {
            experiment: eval_config_snapshot(experiment_config(base_config, experiment))
            for experiment in experiments
        },
    }
    if args.compare:
        config_snapshot["compare"] = ",".join(experiments)
    else:
        config_snapshot["rerank_enabled"] = not args.no_rerank
        config_snapshot["effective_config"] = config_snapshot["experiment_configs"].get(experiments[0])
    return config_snapshot


def build_checkpoint_config(
    args: argparse.Namespace,
    experiments: List[str],
    all_cases: List[Dict[str, Any]],
    base_config: RAGConfig,
) -> Dict[str, Any]:
    return {
        "cases": str(Path(args.cases)),
        "case_ids": [case["id"] for case in all_cases],
        "compare": ",".join(experiments) if args.compare else None,
        "retrieval_mode": args.retrieval_mode if not args.compare else None,
        "top_k": args.top_k,
        "candidate_k": args.candidate_k,
        "retrieval_only": args.retrieval_only,
        "enable_judge": args.enable_judge,
        "judge_model": args.judge_model,
        "judge_provider": args.judge_provider or base_config.llm_provider,
        "llm_provider": base_config.llm_provider,
        "llm_model": base_config.llm_model,
        "llm_base_url": base_config.llm_base_url,
        "llm_thinking_enabled": base_config.llm_thinking_enabled,
        "no_rerank": args.no_rerank,
        "parser_mode": args.parser_mode,
        "experiment_configs": {
            experiment: eval_config_snapshot(experiment_config(base_config, experiment))
            for experiment in experiments
        },
    }


def select_case_ids(cases: List[Dict[str, Any]], case_ids: Optional[str]) -> List[Dict[str, Any]]:
    if not case_ids:
        return cases
    selected_ids = {item.strip() for item in case_ids.split(",") if item.strip()}
    return [case for case in cases if case.get("id") in selected_ids]


def select_case_range(
    cases: List[Dict[str, Any]],
    case_start: Optional[int],
    case_end: Optional[int],
) -> List[Dict[str, Any]]:
    start = case_start if case_start is not None else 0
    end = case_end if case_end is not None else len(cases)
    if start < 0 or end < start:
        raise ValueError("--case-start/--case-end range is invalid.")
    return cases[start:end]


def run_eval(
    cases: List[Dict[str, Any]],
    retrieval_mode: str,
    rerank_enabled: Optional[bool],
    top_k: int,
    candidate_k: Optional[int],
    retrieval_only: bool,
    enable_judge: bool,
    judge_model: Optional[str],
    judge_provider: Optional[str],
    parser_mode: Optional[str],
    experiment: str,
    base_config: RAGConfig,
    checkpoint: CheckpointStore,
    existing_by_key: Dict[Tuple[str, str], Dict[str, Any]],
    continue_on_error: bool,
    stop_on_rate_limit: bool,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    skipped_results = []
    all_cases_completed = bool(cases)
    for case in cases:
        existing_record = existing_by_key.get((experiment, case["id"]))
        if existing_record and existing_record.get("status") == "completed" and existing_record.get("result"):
            skipped_results.append(existing_record["result"])
        else:
            all_cases_completed = False
            break
    if all_cases_completed:
        for case in cases:
            print(f"\n[{experiment}] {case['id']}: skipped, loaded from checkpoint.")
        return skipped_results, aggregate_results(skipped_results)

    config = experiment_config(base_config, experiment)
    if candidate_k is not None:
        config = replace(config, retrieval_candidate_k=candidate_k)
    judge = None
    if enable_judge:
        judge_config = resolve_judge_config(
            provider=judge_provider or config.llm_provider,
            model_name=judge_model or config.llm_model,
            config=config,
        )
        judge = create_judge(
            True,
            provider=judge_config["provider"],
            model_name=judge_config["model_name"],
            base_url=judge_config["base_url"],
            api_key_file=judge_config["api_key_file"],
            thinking_enabled=judge_config["thinking_enabled"],
            max_retries=judge_config["max_retries"],
            timeout_seconds=judge_config["timeout_seconds"],
        )

    rag_system = RecipeRAGSystem(
        config=config,
        require_api_key=not retrieval_only,
        parser_mode=parser_mode,
        retrieval_mode=retrieval_mode,
        rerank_enabled=rerank_enabled,
    )
    rag_system.initialize_system(include_generation=not retrieval_only, include_index=True)
    rag_system.build_knowledge_base(build_index=True)

    results = []
    for case in cases:
        existing_record = existing_by_key.get((experiment, case["id"]))
        if existing_record and existing_record.get("status") == "completed" and existing_record.get("result"):
            print(f"\n[{experiment}] {case['id']}: skipped, loaded from checkpoint.")
            results.append(existing_record["result"])
            continue

        print(f"\n[{experiment}] {case['id']}: {case['question']}")
        started_at = utc_timestamp()
        try:
            result = evaluate_one_case(
                rag_system,
                case,
                experiment=experiment,
                top_k=top_k,
                retrieval_only=retrieval_only,
                judge=judge,
            )
        except KeyboardInterrupt as exc:
            checkpoint.append_failed(experiment, case["id"], exc, started_at)
            raise
        except Exception as exc:
            checkpoint.append_failed(experiment, case["id"], exc, started_at)
            if is_rate_limit_error(exc) and stop_on_rate_limit:
                raise EvaluationStopped(f"Rate limit reached while evaluating {experiment}/{case['id']}: {exc}") from exc
            if not continue_on_error:
                raise
            print(f"  Failed: {exc.__class__.__name__}: {exc}")
            continue

        checkpoint.append_completed(experiment, case["id"], result, started_at)
        existing_by_key[(experiment, case["id"])] = {
            "status": "completed",
            "result": result,
        }
        results.append(result)
        print_case_summary(result)

    return results, aggregate_results(results)


def evaluate_one_case(
    rag_system: RecipeRAGSystem,
    case: Dict[str, Any],
    experiment: str,
    top_k: int,
    retrieval_only: bool,
    judge: Any,
) -> Dict[str, Any]:
    total_start = time.perf_counter()
    retrieval_start = time.perf_counter()
    final_docs = retrieve_docs(rag_system, case["question"], top_k=top_k)
    retrieval_latency_ms = elapsed_ms(retrieval_start)
    debug = dict(rag_system.retrieval_module.last_debug or {})
    context_docs = rag_system.data_module.get_parent_documents(final_docs)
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
        context_docs,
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
            if is_rate_limit_error(exc):
                raise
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
            if is_rate_limit_error(exc):
                raise
            judge_scores = {"error": str(exc), "faithfulness": "skipped", "answer_relevance": "skipped"}
        metrics = apply_judge_scores(metrics, judge_scores)
    if judge:
        metrics["system"]["judge_llm_api_calls"] = judge_call_count

    return {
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
        "context_assembly": debug.get("context_assembly"),
    }


def is_rate_limit_error(exc: BaseException) -> bool:
    error_type = exc.__class__.__name__.lower()
    message = str(exc).lower()
    return "ratelimit" in error_type or "rate limit" in message or "too many requests" in message or " 429" in message


def retrieve_docs(rag_system: RecipeRAGSystem, question: str, top_k: int):
    if rag_system.config.retrieval_mode == "dense_only":
        return rag_system.retrieval_module.dense_search(question, top_k=top_k)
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
    if experiment == "dense_only":
        return "dense_only", False
    if experiment == "basic":
        return "basic", None
    if experiment == "enhanced":
        return "enhanced", None
    if experiment == "enhanced_no_rerank":
        return "enhanced", False
    if experiment == "full_rag":
        return "enhanced", True
    raise ValueError(f"Unknown experiment: {experiment}")


def experiment_config(base_config: RAGConfig, experiment: str) -> RAGConfig:
    if experiment in {"dense_only", "dense_only_no_rerank"}:
        return replace(
            base_config,
            retrieval_mode="dense_only",
            query_expansion_enabled=False,
            noise_filter_enabled=False,
            metadata_boost_enabled=False,
            rerank_enabled=False,
            context_assembly_enabled=False,
            context_dedup_enabled=False,
            context_near_dedup_enabled=False,
            context_noise_filter_enabled=False,
            context_adjacent_merge_enabled=False,
            context_compression_enabled=False,
        )
    if experiment == "full_rag":
        return replace(
            base_config,
            retrieval_mode="enhanced",
            query_expansion_enabled=True,
            noise_filter_enabled=True,
            metadata_boost_enabled=True,
            rerank_enabled=True,
            context_assembly_enabled=True,
            context_dedup_enabled=True,
            context_near_dedup_enabled=True,
            context_noise_filter_enabled=True,
            context_adjacent_merge_enabled=True,
            context_compression_enabled=True,
        )
    if experiment == "basic_no_rerank":
        return replace(base_config, retrieval_mode="basic", rerank_enabled=False)
    return replace(base_config, retrieval_mode="enhanced" if experiment == "enhanced_no_rerank" else experiment)


def eval_config_snapshot(config: RAGConfig) -> Dict[str, Any]:
    return {
        "retrieval_mode": config.retrieval_mode,
        "query_expansion_enabled": config.query_expansion_enabled,
        "noise_filter_enabled": config.noise_filter_enabled,
        "metadata_boost_enabled": config.metadata_boost_enabled,
        "retrieval_dense_k": config.retrieval_dense_k,
        "retrieval_bm25_k": config.retrieval_bm25_k,
        "retrieval_candidate_k": config.retrieval_candidate_k,
        "retrieval_final_k": config.retrieval_final_k,
        "rerank_enabled": config.rerank_enabled,
        "context_assembly_enabled": config.context_assembly_enabled,
        "context_dedup_enabled": config.context_dedup_enabled,
        "context_near_dedup_enabled": config.context_near_dedup_enabled,
        "context_noise_filter_enabled": config.context_noise_filter_enabled,
        "context_adjacent_merge_enabled": config.context_adjacent_merge_enabled,
        "context_compression_enabled": config.context_compression_enabled,
        "context_top_n": config.context_top_n,
        "chunk_strategy": config.chunk_strategy,
        "embedding_provider": config.embedding_provider,
        "embedding_model": config.embedding_model,
        "qdrant_collection_name": config.qdrant_collection_name,
        "llm_provider": config.llm_provider,
        "llm_model": config.llm_model,
        "llm_base_url": config.llm_base_url,
        "llm_thinking_enabled": config.llm_thinking_enabled,
    }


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
