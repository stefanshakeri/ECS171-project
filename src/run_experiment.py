"""Run one HPO run (PROJECT_PLAN §2, §6–§8).

    python -m src.run_experiment --method random --dataset mnist --seed 0
    python -m src.run_experiment --method llm_error --dataset fashion_mnist --seed 2 --trials 30

The loop is identical for every method; only optimizer.propose() differs:
    propose -> validate -> train on train split -> score on val -> log -> append to history
Failed trials (including invalid proposals) still use up one of the `trials`.
After the last trial, the best config by validation accuracy is retrained and scored once
on the test set.

Seeding: `seed` drives the optimizer (random-search sampling) AND every trial's training
(weight init, minibatch order), so within a run the objective is a deterministic function of
the config. The data split uses `data.split_seed` from the config, fixed across all runs.
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from .data import load_from_config
from .logging_utils import RAW_DIR, ROOT, RunLogger
from .optimizers import METHODS
from .search_space import InvalidConfig, SearchSpace
from .train import (FAILURE_MAX_TRAIN_LOSS, evaluate_proposal, evaluate_test,
                    invalid_proposal_result)
from .trial import Trial, TrialResult

DEFAULT_CONFIG = ROOT / "configs" / "experiment.yaml"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def summarize_run(results: list[TrialResult], checkpoints: list[int]) -> dict[str, Any]:
    """Run-level metrics from PROJECT_PLAN §2. Pure function: also usable by analysis code."""
    best_so_far, best = [], 0.0
    for r in results:
        if not r.failed:
            best = max(best, r.val_acc)
        best_so_far.append(best)
    ok = [i for i, r in enumerate(results) if not r.failed]
    best_idx = max(ok, key=lambda i: results[i].val_acc) if ok else None
    failed_trials = [i + 1 for i, r in enumerate(results) if r.failed]
    by_type: dict[str, int] = {}
    for r in results:
        if r.failed:
            by_type[r.failure_type] = by_type.get(r.failure_type, 0) + 1
    return {
        "n_trials": len(results),
        "best_trial": best_idx + 1 if best_idx is not None else None,
        "best_val_acc": results[best_idx].val_acc if best_idx is not None else None,
        "best_so_far": best_so_far,
        "best_val_at": {str(c): best_so_far[c - 1] for c in checkpoints if c <= len(results)},
        "n_failed": len(failed_trials),
        "pct_failed": 100.0 * len(failed_trials) / len(results) if results else 0.0,
        # Trial number after which the method stops failing (0 = never failed).
        "last_failed_trial": failed_trials[-1] if failed_trials else 0,
        "failures_by_type": by_type,
    }


def run(method: str, dataset: str, seed: int, trials: int, cfg: dict,
        epochs: int | None = None, out_dir: Path = RAW_DIR, splits=None,
        optimizer=None, space: SearchSpace | None = None, verbose: bool = True) -> dict:
    """Execute one run and write its log. Returns the final record.

    `splits`, `optimizer` and `space` can be injected (tests); by default they are built
    from `cfg` and the repo's configs.
    """
    epochs = epochs if epochs is not None else cfg["training"]["epochs"]
    threshold = cfg["training"]["failure_val_acc_threshold"]
    max_loss = cfg["training"].get("failure_max_train_loss", FAILURE_MAX_TRAIN_LOSS)
    seed_everything(seed)

    space = space or SearchSpace.load()
    weight_init = space.fixed.get("weight_init", "glorot_uniform")
    if splits is None:
        data_cfg = dict(cfg["data"])
        root = Path(data_cfg.get("root", "data"))
        data_cfg["root"] = root if root.is_absolute() else ROOT / root
        splits = load_from_config(dataset, data_cfg)
    train_ds, val_ds, test_ds = splits

    is_llm = method.startswith("llm_")
    if optimizer is None:
        llm_kwargs = cfg.get("llm", {}) if is_llm else {}
        optimizer = METHODS[method](space, seed=seed, dataset=dataset,
                                    total_trials=trials, **llm_kwargs)

    logger = RunLogger(dataset, method, seed, out_dir)
    history: list[Trial] = []
    start = time.perf_counter()
    tokens = {"input_tokens": 0, "output_tokens": 0}

    for t in range(1, trials + 1):
        try:
            raw = optimizer.propose(history)
        except InvalidConfig as e:  # unparseable / refused LLM reply: a failed trial
            config, result = {}, invalid_proposal_result(e)
        else:
            config, result = evaluate_proposal(raw, space, train_ds, val_ds, epochs, seed,
                                               threshold, max_loss)
        history.append(Trial(t, config, result))

        call = dict(getattr(optimizer, "last_call", {}) or {})
        for k in tokens:
            tokens[k] += call.get(k) or 0
        best = summarize_run([h.result for h in history], [])["best_so_far"][-1]
        logger.log_trial(trial=t, config=config, **result.to_dict(), best_so_far=best,
                         train_seed=seed, epochs=epochs, **call)
        if verbose:
            status = f"FAILED ({result.failure_type})" if result.failed else f"{result.val_acc:.4f}"
            print(f"[{logger.run_id}] trial {t:>2}/{trials}: val={status:<24} "
                  f"best={best:.4f}  ({result.train_time_s:.1f}s)", flush=True)

    summary = summarize_run([h.result for h in history], cfg.get("checkpoints", []))
    best_config, test_acc = None, None
    if summary["best_trial"] is not None:
        best_config = history[summary["best_trial"] - 1].config
        test_acc = evaluate_test(best_config, train_ds, test_ds, epochs, seed, weight_init)

    final = dict(
        **summary,
        best_config=best_config,
        test_acc=test_acc,
        wall_time_s=time.perf_counter() - start,
        **(tokens if is_llm else {}),
        run_config={
            "trials": trials, "epochs": epochs, "train_seed": seed,
            "failure_val_acc_threshold": threshold, "failure_max_train_loss": max_loss,
            "data": cfg["data"],
            "fixed": space.fixed, "llm": cfg.get("llm") if is_llm else None,
            "device": "cuda" if torch.cuda.is_available() else "cpu",
        },
    )
    logger.log_final(**final)
    if verbose:
        test = f"{test_acc:.4f}" if test_acc is not None else "n/a"
        print(f"[{logger.run_id}] done: best val={summary['best_val_acc']} "
              f"(trial {summary['best_trial']}), test={test}, "
              f"failed={summary['n_failed']}/{trials} -> {logger.path}", flush=True)
    return final


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--method", required=True, choices=sorted(METHODS))
    ap.add_argument("--dataset", required=True, choices=["mnist", "fashion_mnist"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trials", type=int, default=None,
                    help="default: trials_per_run from the config")
    ap.add_argument("--epochs", type=int, default=None,
                    help="default: training.epochs from the config")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--train-subsample", type=int, default=None,
                    help="override data.train_subsample (e.g. 10000 for quick runs)")
    ap.add_argument("--out-dir", default=str(RAW_DIR),
                    help="where the JSONL log goes (default: results/raw)")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.train_subsample is not None:
        cfg["data"]["train_subsample"] = args.train_subsample
    run(args.method, args.dataset, args.seed,
        trials=args.trials if args.trials is not None else cfg["trials_per_run"],
        cfg=cfg, epochs=args.epochs, out_dir=Path(args.out_dir))


if __name__ == "__main__":
    main()
