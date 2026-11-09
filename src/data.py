"""Dataset loading with a fixed, seeded train/val split.

Splits (identical for every method):
    train: 50k from the official train set
    val:   10k from the official train set (the HPO objective)
    test:  official 10k test set (final evaluation only; never shown to optimizers)
"""
from __future__ import annotations

DATASETS = {"mnist": "MNIST", "fashion_mnist": "FashionMNIST"}


def load_splits(dataset: str, root: str = "data/", split_seed: int = 0,
                val_size: int = 10_000, train_subsample: int | None = None):
    """Return (train, val, test) datasets of flattened 784-dim tensors scaled to [0, 1].

    TODO: use torchvision.datasets.<MNIST|FashionMNIST>(root, download=True),
    flatten with transforms, split with torch.Generator().manual_seed(split_seed).
    """
    raise NotImplementedError
