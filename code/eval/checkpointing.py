import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def utc_timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def make_run_id(prefix: str = "eval") -> str:
    return f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"


def stable_hash(payload: Dict[str, Any]) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def checkpoint_path(checkpoint_dir: Path, run_id: str) -> Path:
    return checkpoint_dir / f"{run_id}.jsonl"


def result_key(experiment: str, case_id: str) -> Tuple[str, str]:
    return experiment, case_id


class CheckpointStore:
    def __init__(self, checkpoint_dir: Path, run_id: str, config_hash: str, allow_config_mismatch: bool = False):
        self.checkpoint_dir = checkpoint_dir
        self.run_id = run_id
        self.config_hash = config_hash
        self.allow_config_mismatch = allow_config_mismatch
        self.path = checkpoint_path(checkpoint_dir, run_id)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def load_records(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        records = []
        for line_number, line in enumerate(self.path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            record = json.loads(line)
            record_hash = record.get("config_hash")
            if record_hash and record_hash != self.config_hash and not self.allow_config_mismatch:
                raise ValueError(
                    f"Checkpoint config mismatch at {self.path}:{line_number}. "
                    "Use a different --run-id or pass --allow-config-mismatch."
                )
            records.append(record)
        return records

    def append_completed(self, experiment: str, case_id: str, result: Dict[str, Any], started_at: str) -> None:
        self.append_record(
            {
                "run_id": self.run_id,
                "config_hash": self.config_hash,
                "experiment": experiment,
                "case_id": case_id,
                "status": "completed",
                "started_at": started_at,
                "finished_at": utc_timestamp(),
                "result": result,
                "error": None,
            }
        )

    def append_failed(self, experiment: str, case_id: str, error: BaseException, started_at: str) -> None:
        self.append_record(
            {
                "run_id": self.run_id,
                "config_hash": self.config_hash,
                "experiment": experiment,
                "case_id": case_id,
                "status": "failed",
                "started_at": started_at,
                "finished_at": utc_timestamp(),
                "result": None,
                "error": {
                    "type": error.__class__.__name__,
                    "message": str(error),
                },
            }
        )

    def append_record(self, record: Dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def latest_records_by_key(records: Iterable[Dict[str, Any]]) -> Dict[Tuple[str, str], Dict[str, Any]]:
    latest: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for record in records:
        experiment = record.get("experiment")
        case_id = record.get("case_id")
        if experiment and case_id:
            latest[result_key(experiment, case_id)] = record
    return latest


def completed_results(records: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    latest = latest_records_by_key(records)
    results = []
    for record in latest.values():
        if record.get("status") == "completed" and record.get("result"):
            results.append(record["result"])
    return results


def checkpoint_stats(records: Iterable[Dict[str, Any]], expected_total: Optional[int] = None) -> Dict[str, Any]:
    latest = latest_records_by_key(records)
    completed = sum(1 for record in latest.values() if record.get("status") == "completed")
    failed_records = [record for record in latest.values() if record.get("status") == "failed"]
    stats = {
        "checkpoint_records": len(latest),
        "checkpoint_completed": completed,
        "checkpoint_failed": len(failed_records),
        "checkpoint_failures": [
            {
                "experiment": record.get("experiment"),
                "case_id": record.get("case_id"),
                "error": record.get("error"),
                "finished_at": record.get("finished_at"),
            }
            for record in failed_records
        ],
    }
    if expected_total is not None:
        stats["checkpoint_expected_total"] = expected_total
        stats["checkpoint_pending"] = max(expected_total - completed - len(failed_records), 0)
    return stats
