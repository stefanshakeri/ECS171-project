"""Load the search space, sample random configs, and validate LLM proposals."""
from __future__ import annotations

import math
import random
from pathlib import Path

import yaml

from .trial import Config

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "configs" / "search_space.yaml"


class InvalidConfig(ValueError):
    """Raised when a proposed config is missing keys or out of range."""


class SearchSpace:
    def __init__(self, spec: dict):
        self.spec = spec

    @classmethod
    def load(cls, path: str | Path = DEFAULT_PATH) -> "SearchSpace":
        with open(path) as f:
            return cls(yaml.safe_load(f))

    @property
    def names(self) -> list[str]:
        return list(self.spec)

    def to_blind(self, config: Config) -> Config:
        return {self.spec[k]["blind_name"]: v for k, v in config.items()}

    def from_blind(self, config: Config) -> Config:
        back = {p["blind_name"]: k for k, p in self.spec.items()}
        return {back.get(k, k): v for k, v in config.items()}

    def sample(self, rng: random.Random) -> Config:
        """Draw one config i.i.d. (random search)."""
        config = {}
        for name, p in self.spec.items():
            if p["type"] == "categorical":
                config[name] = rng.choice(p["choices"])
                continue
            if rng.random() < p.get("zero_prob", 0.0):
                config[name] = 0.0
                continue
            lo, hi = p["low"], p["high"]
            if p.get("log"):
                val = math.exp(rng.uniform(math.log(lo), math.log(hi)))
            else:
                val = rng.uniform(lo, hi)
            config[name] = int(round(val)) if p["type"] == "int" else val
        return config

    def validate(self, config: Config) -> Config:
        """Return a cleaned config or raise InvalidConfig. Out-of-range values are rejected,
        not clipped, so the LLM's invalid proposals count as failed trials."""
        missing = set(self.spec) - set(config)
        if missing:
            raise InvalidConfig(f"missing keys: {sorted(missing)}")
        clean = {}
        for name, p in self.spec.items():
            v = config[name]
            if p["type"] == "categorical":
                if v not in p["choices"]:
                    raise InvalidConfig(f"{name}={v!r} not in {p['choices']}")
                clean[name] = v
                continue
            try:
                v = float(v)
            except (TypeError, ValueError):
                raise InvalidConfig(f"{name}={v!r} is not numeric")
            if p.get("zero_prob") and v == 0.0:
                clean[name] = 0.0
                continue
            if not p["low"] <= v <= p["high"]:
                raise InvalidConfig(f"{name}={v} outside [{p['low']}, {p['high']}]")
            clean[name] = int(round(v)) if p["type"] == "int" else v
        return clean
