"""One-hidden-layer MLP parameterized by hidden units and activation.

Weight init is fixed by `fixed.weight_init` / `fixed.bias_init` in configs/search_space.yaml.
"""
from __future__ import annotations

import torch.nn as nn

ACTIVATIONS = {"sigmoid": nn.Sigmoid, "tanh": nn.Tanh, "relu": nn.ReLU}

WEIGHT_INITS = {
    "glorot_uniform": nn.init.xavier_uniform_,
    "glorot_normal": nn.init.xavier_normal_,
}


def build_mlp(hidden_units: int, activation: str, input_dim: int = 784,
              num_classes: int = 10, weight_init: str = "glorot_uniform") -> nn.Module:
    model = nn.Sequential(
        nn.Linear(input_dim, hidden_units),
        ACTIVATIONS[activation](),
        nn.Linear(hidden_units, num_classes),
    )
    for layer in model:
        if isinstance(layer, nn.Linear):
            WEIGHT_INITS[weight_init](layer.weight)
            nn.init.zeros_(layer.bias)
    return model
