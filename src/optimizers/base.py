"""Common optimizer interface. Only propose() differs between methods."""
from __future__ import annotations

from abc import ABC, abstractmethod

from ..search_space import SearchSpace
from ..trial import Config, Trial


class Optimizer(ABC):
    def __init__(self, space: SearchSpace, seed: int, **kwargs):
        self.space = space
        self.seed = seed

    @abstractmethod
    def propose(self, history: list[Trial]) -> Config:
        """Return the next config to evaluate, given all previous trials."""
