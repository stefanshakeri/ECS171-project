"""JSONL run logs: results/raw/{dataset}_{method}_seed{seed}.jsonl (one line per trial,
plus a final line with type="final"). Format: PROJECT_PLAN §8."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

RAW_DIR = Path(__file__).resolve().parent.parent / "results" / "raw"


def run_id(dataset: str, method: str, seed: int) -> str:
    return f"{dataset}_{method}_seed{seed}"


class RunLogger:
    def __init__(self, dataset: str, method: str, seed: int, out_dir: Path = RAW_DIR):
        self.run_id = run_id(dataset, method, seed)
        self.base = {"run_id": self.run_id, "method": method, "dataset": dataset, "seed": seed}
        out_dir.mkdir(parents=True, exist_ok=True)
        self.path = out_dir / f"{self.run_id}.jsonl"
        self.path.write_text("")  # one file per run; overwrite on rerun

    def _write(self, record: dict[str, Any]) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps({**self.base, **record}) + "\n")

    def log_trial(self, **fields: Any) -> None:
        self._write({"type": "trial", **fields})

    def log_final(self, **fields: Any) -> None:
        self._write({"type": "final", **fields})
