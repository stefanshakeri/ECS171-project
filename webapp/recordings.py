"""Recorded runs that the page can replay without training anything or calling Claude.

Sources, in order: webapp/recordings/<source>/*.jsonl (shipped with the app: the smoke
test and the preliminary random-search runs) and results/raw/*.jsonl (the full
experiment, once it has run). A recording pairs random search with at most one LLM
condition for the same dataset and seed.
"""
from __future__ import annotations

import math
from pathlib import Path

from src.logging_utils import read_run
from src.train import FAILURE_MAX_TRAIN_LOSS

from .settings import ROOT

SOURCES = {
    "raw": ("Full experiment", ROOT / "results" / "raw"),
    "smoke": ("Smoke test", ROOT / "webapp" / "recordings" / "smoke"),
    "prelim": ("Preliminary random search", ROOT / "webapp" / "recordings" / "prelim"),
}
LLM_LABELS = {"llm_error": "LLM, error feedback", "llm_flag": "LLM, failed flag only",
              "llm_blind": "LLM, blind (names hidden)"}
DATASET_LABELS = {"mnist": "MNIST", "fashion_mnist": "Fashion-MNIST"}
TRIAL_FIELDS = ("trial", "config", "val_acc", "failed", "failure_type", "error",
                "observed_val_acc", "loss_curve", "train_time_s", "best_so_far", "prompt",
                "response", "input_tokens", "output_tokens", "served_model", "epochs")


def _runs(directory: Path):
    if not directory.is_dir():
        return
    for path in sorted(directory.glob("*.jsonl")):
        try:
            trials, final = read_run(path)
        except (OSError, ValueError, KeyError):
            continue
        if final is None or not trials:
            continue
        yield trials, final


def _trial(rec: dict) -> dict:
    out = {k: rec.get(k) for k in TRIAL_FIELDS}
    curve = rec.get("loss_curve") or []
    # Runs recorded before the loss rule existed (the smoke test) may contain a trial that
    # the current rule would fail. Flag it instead of silently rewriting the record.
    out["fails_current_rule"] = bool(
        not rec.get("failed") and curve and curve[-1] is not None
        and math.isfinite(curve[-1]) and curve[-1] > FAILURE_MAX_TRAIN_LOSS)
    return out


def catalog() -> dict[str, dict]:
    """id -> recording (metadata plus trials for each lane)."""
    out: dict[str, dict] = {}
    for source, (source_label, directory) in SOURCES.items():
        groups: dict[tuple[str, int], dict[str, tuple]] = {}
        for trials, final in _runs(directory):
            groups.setdefault((final["dataset"], final["seed"]), {})[final["method"]] = (trials, final)
        for (dataset, seed), methods in sorted(groups.items()):
            llms = [m for m in ("llm_error", "llm_flag", "llm_blind") if m in methods] or [None]
            for llm in llms:
                lanes = {}
                if "random" in methods:
                    lanes["random"] = methods["random"]
                if llm:
                    lanes["llm"] = methods[llm]
                if not lanes:
                    continue
                any_final = next(iter(lanes.values()))[1]
                n = max(len(t) for t, _ in lanes.values())
                epochs = (any_final.get("run_config") or {}).get("epochs")
                sub = ((any_final.get("run_config") or {}).get("data") or {}).get("train_subsample")
                rid = f"{source}-{dataset}-seed{seed}" + (f"-{llm}" if llm else "")
                who = " vs. ".join((["Random search"] if "random" in lanes else [])
                                   + ([LLM_LABELS[llm]] if llm else []))
                out[rid] = {
                    "id": rid, "source": source, "source_label": source_label,
                    "dataset": dataset, "seed": seed, "llm_condition": llm,
                    "label": f"{source_label}: {DATASET_LABELS.get(dataset, dataset)}, {who}",
                    "detail": f"{n} trials × {epochs} epoch{'s' if epochs != 1 else ''}, "
                              f"{'all 50,000' if not sub else f'{sub:,}'} training images, seed {seed}",
                    "trials": n, "epochs": epochs, "train_size": sub or 50_000,
                    "lanes": {lane: {
                        "method": final["method"],
                        "trials": [_trial(r) for r in trials],
                        "final": {k: final.get(k) for k in (
                            "best_trial", "best_val_acc", "test_acc", "n_failed",
                            "best_config", "input_tokens", "output_tokens")},
                    } for lane, (trials, final) in lanes.items()},
                }
    return out


def listing() -> list[dict]:
    return [{k: v for k, v in r.items() if k != "lanes"} for r in catalog().values()]
