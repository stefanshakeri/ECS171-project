"""One-hidden-layer MLP parameterized by hidden units and activation."""
from __future__ import annotations

import torch.nn as nn

ACTIVATIONS = {"sigmoid": nn.Sigmoid, "tanh": nn.Tanh, "relu": nn.ReLU}


def build_mlp(hidden_units: int, activation: str,
              input_dim: int = 784, num_classes: int = 10) -> nn.Module:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_units),
        ACTIVATIONS[activation](),
        nn.Linear(hidden_units, num_classes),
    )
