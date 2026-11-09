"""Shared data types used across optimizers, training, and logging."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Optional

# A hyper-parameter configuration, keyed by real names
# (learning_rate, hidden_units, batch_size, l2_penalty, activation).
Config = dict[str, Any]


@dataclass
class TrialResult:
    val_acc: float
    failed: bool
    error: Optional[str] = None
    loss_curve: list[float] = field(default_factory=list)
    train_time_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Trial:
    trial: int          # 1-indexed
    config: Config
    result: TrialResult
