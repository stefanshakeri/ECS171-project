"""JSONL run logs: {out_dir}/{dataset}_{method}_seed{seed}.jsonl. One line per trial
(type="trial"), plus one closing line (type="final") once the run completes. A file
without a final line is an incomplete run. Format: PROJECT_PLAN §8.

Every line is strict JSON: NaN/Inf are written as null.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "results" / "raw"


def run_id(dataset: str, method: str, seed: int) -> str:
    return f"{dataset}_{method}_seed{seed}"


def _clean(obj: Any) -> Any:
    """Make a value strict-JSON safe: non-finite floats -> None, recursively."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


class RunLogger:
    def __init__(self, dataset: str, method: str, seed: int, out_dir: Path = RAW_DIR):
        self.run_id = run_id(dataset, method, seed)
        self.base = {"run_id": self.run_id, "method": method, "dataset": dataset, "seed": seed}
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        self.path = out_dir / f"{self.run_id}.jsonl"
        self.path.write_text("")  # one file per run; overwrite on rerun

    def _write(self, record: dict[str, Any]) -> None:
        line = json.dumps(_clean({**self.base, **record}), allow_nan=False, default=str)
        with open(self.path, "a") as f:
            f.write(line + "\n")

    def log_trial(self, **fields: Any) -> None:
        self._write({"type": "trial", **fields})

    def log_final(self, **fields: Any) -> None:
        self._write({"type": "final", **fields})


def read_run(path: str | Path) -> tuple[list[dict], dict | None]:
    """Return (trial records, final record or None if the run is incomplete)."""
    trials, final = [], None
    for line in Path(path).read_text().splitlines():
        rec = json.loads(line)
        if rec["type"] == "trial":
            trials.append(rec)
        elif rec["type"] == "final":
            final = rec
    return trials, final
