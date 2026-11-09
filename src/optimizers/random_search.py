"""Random search baseline (Bergstra & Bengio, 2012): i.i.d. samples, ignores history."""
from __future__ import annotations

import random

from .base import Optimizer


class RandomSearch(Optimizer):
    def __init__(self, space, seed, **kwargs):
        super().__init__(space, seed)
        self.rng = random.Random(seed)

    def propose(self, history):
        return self.space.sample(self.rng)
