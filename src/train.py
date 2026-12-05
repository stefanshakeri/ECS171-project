"""Train an MLP for one config and return its validation result.

This is the black-box objective. It is identical for every optimizer.

Failed-trial rule (PROJECT_PLAN §6). A trial FAILS if any of these happen:
  diverged          training loss becomes NaN/Inf (training stops at that batch)
  below_chance      final validation accuracy <= failure_threshold (default 0.15;
                    chance for 10 classes is 0.10)
  high_loss         final-epoch mean training loss > max_train_loss (default
                    ln(10) ~= 2.303, the loss of uniform guessing over 10 classes):
                    training blew up even though the loss stayed finite. Cross-entropy
                    with saturating tanh/sigmoid rarely reaches NaN, so this is how
                    "diverged" runs at high learning rates are actually caught.
                    (below_chance takes precedence if both apply.)
  exception         any runtime error during training/evaluation (OOM, bad shape, ...)
  invalid_proposal  the optimizer's config is unparseable or out of range; nothing is
                    trained, but the trial still counts against the trial budget

Every failed trial gets val_acc = FAILED_VAL_ACC (0.0) for best-so-far curves. The
measured accuracy, if there is one, is kept in observed_val_acc.
"""
from __future__ import annotations

import math
import time
from typing import Callable, Optional

import torch
import torch.nn as nn

from .model import build_mlp
from .search_space import InvalidConfig, SearchSpace
from .trial import Config, TrialResult

FAILURE_VAL_ACC_THRESHOLD = 0.15
FAILURE_MAX_TRAIN_LOSS = math.log(10)  # cross-entropy of a uniform 10-class guess
FAILED_VAL_ACC = 0.0
FAILURE_TYPES = ("diverged", "below_chance", "high_loss", "exception", "invalid_proposal")
MAX_ERROR_CHARS = 500  # keep error messages prompt-sized


def _failed(failure_type: str, error: str, **kw) -> TrialResult:
    assert failure_type in FAILURE_TYPES, failure_type
    return TrialResult(val_acc=FAILED_VAL_ACC, failed=True, failure_type=failure_type,
                       error=error[:MAX_ERROR_CHARS], **kw)


def invalid_proposal_result(exc: Exception | str) -> TrialResult:
    """Result for a proposal that could not be parsed or validated (nothing is trained)."""
    return _failed("invalid_proposal", f"invalid proposal: {exc}")


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def _accuracy(model: nn.Module, X: torch.Tensor, y: torch.Tensor, batch: int = 10_000) -> float:
    model.eval()
    correct = 0
    for i in range(0, len(X), batch):
        correct += (model(X[i:i + batch]).argmax(dim=1) == y[i:i + batch]).sum().item()
    return correct / len(X)


class _Diverged(Exception):
    pass


class TrialCancelled(Exception):
    """Raised by a progress callback to stop training (not a failed trial)."""


# progress(epoch, batch, n_batches, mean loss of the last few batches). Used by the web
# demo to stream a live loss curve; the experiments never pass it. It may raise to cancel.
ProgressFn = Callable[[int, int, int, float], None]


def _fit(config: Config, train_ds, epochs: int, seed: int, device: torch.device,
         loss_curve: list[float], weight_init: str = "glorot_uniform",
         progress: Optional[ProgressFn] = None, progress_points: int = 20) -> nn.Module:
    """Train with plain SGD (constant LR, no momentum). Appends each epoch's mean loss to
    `loss_curve` in place, so a caller still has the partial curve if this raises.

    L2 is applied through SGD weight_decay (adds l2_penalty * w to every gradient).
    If `progress` is given it is called about `progress_points` times per epoch; it does
    not change the training itself."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    X, y = (t.to(device) for t in train_ds.tensors)
    model = build_mlp(int(config["hidden_units"]), config["activation"],
                      input_dim=X.shape[1], weight_init=weight_init).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=float(config["learning_rate"]),
                          weight_decay=float(config["l2_penalty"]))
    loss_fn = nn.CrossEntropyLoss()
    bs = int(config["batch_size"])
    batches_per_epoch = math.ceil(len(X) / bs)
    every = max(1, batches_per_epoch // max(1, progress_points))

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(X), generator=gen).to(device)
        total, n_batches, window, n_window = 0.0, 0, 0.0, 0
        for b, i in enumerate(range(0, len(X), bs), start=1):
            idx = perm[i:i + bs]
            loss = loss_fn(model(X[idx]), y[idx])
            if not torch.isfinite(loss):
                raise _Diverged(f"training loss became {loss.item()} at epoch {epoch}, batch {b}")
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            n_batches += 1
            if progress is not None:
                window += loss.item()
                n_window += 1
                if b % every == 0 or b == batches_per_epoch:
                    progress(epoch, b, batches_per_epoch, window / n_window)
                    window, n_window = 0.0, 0
        loss_curve.append(total / n_batches)
    return model


def train_and_evaluate(config: Config, train_ds, val_ds, epochs: int, seed: int,
                       failure_threshold: float = FAILURE_VAL_ACC_THRESHOLD,
                       weight_init: str = "glorot_uniform",
                       max_train_loss: float = FAILURE_MAX_TRAIN_LOSS,
                       progress: Optional[ProgressFn] = None) -> TrialResult:
    """Train one (already validated) config and score it on val, applying the failure rule.

    Never raises for a bad config: every problem becomes a failed TrialResult. The one
    exception is an error raised by `progress` itself (the web demo uses that to cancel),
    which propagates as TrialCancelled.
    """
    device = _device()
    loss_curve: list[float] = []
    start = time.perf_counter()
    try:
        model = _fit(config, train_ds, epochs, seed, device, loss_curve, weight_init,
                     progress=progress)
        X_val, y_val = (t.to(device) for t in val_ds.tensors)
        acc = _accuracy(model, X_val, y_val)
    except TrialCancelled:
        raise
    except _Diverged as e:
        return _failed("diverged", f"diverged: {e}", loss_curve=loss_curve,
                       train_time_s=time.perf_counter() - start)
    except Exception as e:  # noqa: BLE001: any runtime error is a failed trial, by design
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return _failed("exception", f"{type(e).__name__}: {e}", loss_curve=loss_curve,
                       train_time_s=time.perf_counter() - start)
    elapsed = time.perf_counter() - start

    if math.isnan(acc) or acc <= failure_threshold:
        return _failed("below_chance",
                       f"validation accuracy {acc:.4f} <= failure threshold {failure_threshold}",
                       observed_val_acc=acc, loss_curve=loss_curve, train_time_s=elapsed)
    if loss_curve and loss_curve[-1] > max_train_loss:
        return _failed("high_loss",
                       f"final training loss {loss_curve[-1]:.2f} > {max_train_loss:.3f} "
                       f"(worse than uniform guessing)",
                       observed_val_acc=acc, loss_curve=loss_curve, train_time_s=elapsed)
    return TrialResult(val_acc=acc, failed=False, observed_val_acc=acc,
                       loss_curve=loss_curve, train_time_s=elapsed)


def evaluate_proposal(raw_config: Config, space: SearchSpace, train_ds, val_ds,
                      epochs: int, seed: int,
                      failure_threshold: float = FAILURE_VAL_ACC_THRESHOLD,
                      max_train_loss: float = FAILURE_MAX_TRAIN_LOSS,
                      progress: Optional[ProgressFn] = None
                      ) -> tuple[Config, TrialResult]:
    """Validate an optimizer's raw proposal, then train it. This is the single entry point
    the experiment runner should use for every trial, for every method.

    Returns (config, result). The config is the cleaned one, or the raw proposal if it was
    invalid (so the log shows what was actually proposed).

    If the proposal could not even be produced or parsed (e.g. the LLM returned non-JSON),
    the runner should catch that and use invalid_proposal_result(exc) directly.
    """
    try:
        config = space.validate(raw_config)
    except InvalidConfig as e:
        return raw_config, invalid_proposal_result(e)
    return config, train_and_evaluate(
        config, train_ds, val_ds, epochs, seed, failure_threshold,
        weight_init=space.fixed.get("weight_init", "glorot_uniform"),
        max_train_loss=max_train_loss, progress=progress)


def evaluate_test(config: Config, train_ds, test_ds, epochs: int, seed: int,
                  weight_init: str = "glorot_uniform") -> float | None:
    """Retrain the best-by-validation config and return its test accuracy. Call once per
    run, at the end; the test set is never shown to any optimizer.

    Uses the same training seed as the trial, so on CPU this rebuilds exactly the model that
    was scored on validation (GPU kernels may differ slightly). Returns None if retraining
    fails, which should not happen for a config that already succeeded.
    """
    device = _device()
    try:
        model = _fit(config, train_ds, epochs, seed, device, [], weight_init)
        X_test, y_test = (t.to(device) for t in test_ds.tensors)
        return _accuracy(model, X_test, y_test)
    except Exception:  # noqa: BLE001: reported as a missing test accuracy, not a crash
        return None


def summarize_loss_curve(loss_curve: list[float], diverged: bool = False) -> str:
    """Short text summary for the llm_error/llm_blind prompts (PROJECT_PLAN §7), e.g.
        'loss: 2.30 -> 0.41 over 10 epochs, monotone decreasing'
        'loss: 2.30 -> 1.10 -> NaN at epoch 3'
    `loss_curve` holds completed epochs only; with diverged=True the NaN happened in the
    epoch after the last completed one.
    """
    if diverged:
        epoch = len(loss_curve) + 1
        if not loss_curve:
            return f"loss: NaN at epoch {epoch}"
        if len(loss_curve) == 1:
            return f"loss: {loss_curve[0]:.2f} -> NaN at epoch {epoch}"
        return f"loss: {loss_curve[0]:.2f} -> {loss_curve[-1]:.2f} -> NaN at epoch {epoch}"
    if not loss_curve:
        return "loss: no completed epochs"
    if len(loss_curve) == 1:
        return f"loss: {loss_curve[0]:.2f} after 1 epoch"

    steps = [b - a for a, b in zip(loss_curve, loss_curve[1:])]
    if all(s <= 0 for s in steps):
        shape = "monotone decreasing"
    elif all(s >= 0 for s in steps):
        shape = "monotone increasing"
    elif loss_curve[-1] < loss_curve[0]:
        shape = "decreasing overall, non-monotone"
    else:
        shape = "increasing overall, non-monotone"
    return (f"loss: {loss_curve[0]:.2f} -> {loss_curve[-1]:.2f} "
            f"over {len(loss_curve)} epochs, {shape}")
