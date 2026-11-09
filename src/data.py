"""Dataset loading with a fixed, seeded train/val split (PROJECT_PLAN §4).

Splits (identical for every method):
    train: 50k from the official train set
    val:   10k from the official train set (the HPO objective)
    test:  official 10k test set (final evaluation only; never shown to optimizers)

Images are flattened to 784-dim float32 vectors scaled to [0, 1]. Whole datasets are
held in memory as TensorDatasets (~190 MB each), which is far faster than per-item
torchvision transforms for an MLP.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import TensorDataset
from torchvision import datasets

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "data"

DATASETS = {
    "mnist": datasets.MNIST,
    "fashion_mnist": datasets.FashionMNIST,
}

NUM_CLASSES = 10
INPUT_DIM = 28 * 28


@dataclass
class Splits:
    train: TensorDataset
    val: TensorDataset
    test: TensorDataset

    def __iter__(self):  # allows: train, val, test = load_splits(...)
        return iter((self.train, self.val, self.test))


def _load_official(dataset: str, root: Path, train: bool, download: bool):
    """Return (X, y): X float32 [N, 784] in [0, 1], y int64 [N]."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {sorted(DATASETS)}")
    ds = DATASETS[dataset](str(root), train=train, download=download)
    X = ds.data.reshape(len(ds.data), -1).float().div_(255.0)
    y = ds.targets.long()
    return X, y


def load_splits(dataset: str, root: str | Path = DEFAULT_ROOT, split_seed: int = 0,
                val_size: int = 10_000, train_subsample: int | None = None,
                standardize: bool = False, download: bool = True) -> Splits:
    """Load `dataset` ("mnist" or "fashion_mnist") and return fixed train/val/test splits.

    split_seed:      seeds the shuffle of the official train set before the train/val cut.
                     Keep it fixed across all runs so every method sees the same splits.
    val_size:        images held out of the official train set for validation.
    train_subsample: if set, keep only the first N training images (after the shuffle) to
                     speed up the HPO loop. Val and test are unaffected.
    standardize:     if True, subtract the train-split per-pixel mean and divide by the
                     global train std (stats from train only, applied to all splits).
    """
    root = Path(root)
    X_full, y_full = _load_official(dataset, root, train=True, download=download)
    X_test, y_test = _load_official(dataset, root, train=False, download=download)

    if not 0 < val_size < len(X_full):
        raise ValueError(f"val_size must be in (0, {len(X_full)}), got {val_size}")

    g = torch.Generator().manual_seed(split_seed)
    perm = torch.randperm(len(X_full), generator=g)
    train_idx, val_idx = perm[:-val_size], perm[-val_size:]
    if train_subsample is not None:
        if not 0 < train_subsample <= len(train_idx):
            raise ValueError(f"train_subsample must be in (0, {len(train_idx)}]")
        train_idx = train_idx[:train_subsample]

    X_train, y_train = X_full[train_idx], y_full[train_idx]
    X_val, y_val = X_full[val_idx], y_full[val_idx]

    if standardize:
        mean = X_train.mean(dim=0, keepdim=True)
        std = X_train.std().clamp_min(1e-8)
        X_train, X_val, X_test = [(X - mean) / std for X in (X_train, X_val, X_test)]

    return Splits(
        train=TensorDataset(X_train, y_train),
        val=TensorDataset(X_val, y_val),
        test=TensorDataset(X_test, y_test),
    )


def load_from_config(dataset: str, data_cfg: dict) -> Splits:
    """Convenience wrapper taking the `data:` block of configs/experiment.yaml."""
    return load_splits(
        dataset,
        root=data_cfg.get("root", DEFAULT_ROOT),
        split_seed=data_cfg.get("split_seed", 0),
        val_size=data_cfg.get("val_size", 10_000),
        train_subsample=data_cfg.get("train_subsample"),
        standardize=data_cfg.get("standardize", False),
    )
