"""Shared data types used across optimizers, training, and logging."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional

# A hyper-parameter configuration, keyed by real names
# (learning_rate, hidden_units, batch_size, l2_penalty, activation).
Config = dict[str, Any]


@dataclass
class TrialResult:
    # Objective value. For failed trials this is FAILED_VAL_ACC (0.0), so best-so-far
    # curves never credit a failed trial.
    val_acc: float
    failed: bool
    # One of FAILURE_TYPES (see src/train.py) when failed, else None.
    failure_type: Optional[str] = None
    error: Optional[str] = None
    # Accuracy actually measured on val, kept even when the trial failed
    # (None if training never finished).
    observed_val_acc: Optional[float] = None
    # Mean training loss per completed epoch (finite values only).
    loss_curve: list[float] = field(default_factory=list)
    train_time_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Trial:
    trial: int          # 1-indexed
    config: Config
    result: TrialResult
