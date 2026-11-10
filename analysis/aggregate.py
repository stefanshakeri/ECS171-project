"""Aggregate JSONL run logs into tables (PROJECT_PLAN §10).

    python -m analysis.aggregate                                  # results/raw -> results/summary
    python -m analysis.aggregate --logs results/prelim --out results/summary/prelim

Outputs:
  trials.csv         one row per trial (all runs): config columns, result, best_so_far
  runs.csv           one row per COMPLETE run: best val at each checkpoint, test acc,
                     % failed, last failing trial, failures by type, tokens
  by_method.csv      runs.csv averaged over seeds per dataset x method (mean, std, n)
  accuracy_table.md  report-ready table: mean +/- std per dataset x method

Runs without a final line (crashed or still running) are skipped with a warning.
"""
from __future__ import annotations

import argparse
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.logging_utils import read_run  # noqa: E402
from src.search_space import SearchSpace  # noqa: E402

RAW_DIR = ROOT / "results" / "raw"
SUMMARY_DIR = ROOT / "results" / "summary"
HP_COLS = ["learning_rate", "hidden_units", "batch_size", "l2_penalty", "activation"]
FAILURE_TYPES = ["diverged", "high_loss", "below_chance", "exception", "invalid_proposal"]


def load_logs(logs_dir: str | Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (trials, runs) DataFrames for every complete run in `logs_dir`."""
    trial_rows, run_rows = [], []
    for path in sorted(Path(logs_dir).glob("*.jsonl")):
        trials, final = read_run(path)
        if final is None:
            warnings.warn(f"skipping incomplete run (no final line): {path.name}")
            continue
        for t in trials:
            cfg = t.get("config") or {}
            curve = t.get("loss_curve") or []
            trial_rows.append({
                "run_id": t["run_id"], "method": t["method"], "dataset": t["dataset"],
                "seed": t["seed"], "trial": t["trial"],
                **{hp: cfg.get(hp) for hp in HP_COLS},
                "val_acc": t["val_acc"], "observed_val_acc": t.get("observed_val_acc"),
                "failed": t["failed"], "failure_type": t.get("failure_type"),
                "best_so_far": t["best_so_far"],
                "final_train_loss": curve[-1] if curve else None,
                "n_epochs_completed": len(curve),
                "train_time_s": t.get("train_time_s"),
                "input_tokens": t.get("input_tokens"), "output_tokens": t.get("output_tokens"),
                "served_model": t.get("served_model"),
            })
        best_cfg = final.get("best_config") or {}
        row = {
            "run_id": final["run_id"], "method": final["method"],
            "dataset": final["dataset"], "seed": final["seed"],
            "n_trials": final["n_trials"], "best_trial": final["best_trial"],
            "best_val_acc": final["best_val_acc"], "test_acc": final["test_acc"],
            **{f"best_val_at_{k}": v for k, v in final.get("best_val_at", {}).items()},
            "n_failed": final["n_failed"], "pct_failed": final["pct_failed"],
            "last_failed_trial": final["last_failed_trial"],
            **{f"fail_{ft}": final.get("failures_by_type", {}).get(ft, 0) for ft in FAILURE_TYPES},
            "wall_time_s": final.get("wall_time_s"),
            "input_tokens": final.get("input_tokens"), "output_tokens": final.get("output_tokens"),
            "epochs": final.get("run_config", {}).get("epochs"),
            **{f"best_{hp}": best_cfg.get(hp) for hp in HP_COLS},
        }
        run_rows.append(row)
    return pd.DataFrame(trial_rows), pd.DataFrame(run_rows)


def by_method(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean / std / n over seeds for every numeric run metric, per dataset x method."""
    if runs.empty:
        return pd.DataFrame()
    numeric = runs.select_dtypes("number").drop(columns=["seed"], errors="ignore")
    g = pd.concat([runs[["dataset", "method"]], numeric], axis=1).groupby(["dataset", "method"])
    out = g.agg(["mean", "std", "count"])  # count = runs with a value for that metric
    out.columns = [f"{c}_{stat}" for c, stat in out.columns]
    out.insert(0, "n_runs", g.size())        # all complete runs, including all-failed ones
    return out.reset_index()


def _pm(mean: float, std: float, digits: int = 4) -> str:
    if mean is None or (isinstance(mean, float) and math.isnan(mean)):
        return "n/a"
    if std is None or (isinstance(std, float) and math.isnan(std)):
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def accuracy_table(runs: pd.DataFrame, checkpoints: list[int] = (5, 10, 20, 30)) -> str:
    """Markdown table for the report: best val at checkpoints, test acc, failure metrics."""
    if runs.empty:
        return "_No complete runs._\n"
    cps = [c for c in checkpoints if f"best_val_at_{c}" in runs]
    head = (["Dataset", "Method", "Seeds"] + [f"Val @ {c}" for c in cps]
            + ["Test acc", "% failed", "Last failed trial"])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for (ds, m), g in runs.groupby(["dataset", "method"], sort=True):
        cells = [ds, m, str(len(g))]
        cells += [_pm(g[f"best_val_at_{c}"].mean(), g[f"best_val_at_{c}"].std()) for c in cps]
        cells += [_pm(g["test_acc"].mean(), g["test_acc"].std()),
                  _pm(g["pct_failed"].mean(), g["pct_failed"].std(), 1),
                  _pm(g["last_failed_trial"].mean(), g["last_failed_trial"].std(), 1)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def normalized_configs(trials: pd.DataFrame, space: SearchSpace | None = None) -> np.ndarray:
    """Map each trial's config into [0, 1]^5 (log-scaled where the space is log; L2 = 0 maps
    to 0; categoricals by choice index). NaN where a value is missing (invalid proposals).
    Used for exploration-vs-exploitation analysis."""
    space = space or SearchSpace.load()
    cols = []
    for hp in HP_COLS:
        p = space.spec[hp]
        v = trials[hp]
        if p["type"] == "categorical":
            idx = {c: i for i, c in enumerate(p["choices"])}
            col = v.map(lambda x: idx.get(x, np.nan) / max(len(p["choices"]) - 1, 1)
                        if x is not None else np.nan)
        else:
            x = pd.to_numeric(v, errors="coerce").astype(float)
            lo, hi = p["low"], p["high"]
            if p.get("log"):
                with np.errstate(divide="ignore", invalid="ignore"):
                    col = (np.log(x) - math.log(lo)) / (math.log(hi) - math.log(lo))
                col = col.where(x > 0, 0.0 if p.get("zero_prob") else np.nan)
            else:
                col = (x - lo) / (hi - lo)
            col = col.where(x.notna())
        cols.append(np.asarray(col, dtype=float))
    return np.column_stack(cols)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Aggregate run logs into CSV summaries.")
    ap.add_argument("--logs", default=str(RAW_DIR))
    ap.add_argument("--out", default=str(SUMMARY_DIR))
    args = ap.parse_args(argv)

    trials, runs = load_logs(args.logs)
    if runs.empty:
        sys.exit(f"No complete runs in {args.logs}.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    trials.to_csv(out / "trials.csv", index=False)
    runs.to_csv(out / "runs.csv", index=False)
    by_method(runs).to_csv(out / "by_method.csv", index=False)
    (out / "accuracy_table.md").write_text(accuracy_table(runs))
    print(f"{len(runs)} runs, {len(trials)} trials -> {out}")
    print(accuracy_table(runs))


if __name__ == "__main__":
    main()
