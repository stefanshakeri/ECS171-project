"""Run one HPO run: python -m src.run_experiment --method random --dataset mnist --seed 0

Loop (identical for all methods): propose -> validate -> train -> log -> append to history.
"""
from __future__ import annotations

import argparse

from .optimizers import METHODS


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=sorted(METHODS))
    ap.add_argument("--dataset", required=True, choices=["mnist", "fashion_mnist"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=None, help="override configs/experiment.yaml")
    ap.add_argument("--config", default="configs/experiment.yaml")
    return ap.parse_args()


def main():
    args = parse_args()
    # TODO:
    #  1. load configs/experiment.yaml + SearchSpace; seed python/numpy/torch with args.seed
    #  2. train_ds, val_ds, test_ds = data.load_splits(...)
    #  3. optimizer = METHODS[args.method](space, seed=args.seed, dataset=args.dataset, ...)
    #  4. for t in 1..trials: config = optimizer.propose(history); validate (InvalidConfig
    #     -> failed trial); result = train_and_evaluate(...); logger.log_trial(...); history.append
    #  5. best = argmax val_acc over non-failed trials; test_acc = evaluate_test(best)
    #  6. logger.log_final(best_config=..., best_val_acc=..., test_acc=...)
    raise NotImplementedError


if __name__ == "__main__":
    main()
