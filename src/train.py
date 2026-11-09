"""Train an MLP for one config and return its validation result.

This is the black-box objective. It is identical for every optimizer.
"""
from __future__ import annotations

from .trial import Config, TrialResult


def train_and_evaluate(config: Config, train_ds, val_ds, epochs: int, seed: int,
                       failure_threshold: float = 0.15) -> TrialResult:
    """Train with SGD (lr, batch size, L2 via weight_decay from config) and evaluate on val.

    Marks the trial failed (see PROJECT_PLAN §6) on:
      - NaN/Inf training loss
      - val accuracy <= failure_threshold
      - any runtime exception (store str(exc) in `error`)
    Records per-epoch mean training loss in `loss_curve`.

    TODO: implement.
    """
    raise NotImplementedError


def evaluate_test(config: Config, train_ds, test_ds, epochs: int, seed: int) -> float:
    """Retrain the best config and return test accuracy. Call once per run, at the end.

    TODO: implement.
    """
    raise NotImplementedError


def summarize_loss_curve(loss_curve: list[float]) -> str:
    """Short text summary for the llm_error/llm_blind prompts,
    e.g. 'loss: 2.30 -> 0.41 over 10 epochs, monotone decreasing'.

    TODO: implement.
    """
    raise NotImplementedError
