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
    def __init__(self, spec: dict, fixed: dict | None = None):
        self.spec = spec            # searched hyper-parameters
        self.fixed = fixed or {}    # settings held constant across all trials
        blind = [p["blind_name"] for p in spec.values()]
        if len(set(blind)) != len(blind):
            raise ValueError(f"duplicate blind_name in search space: {blind}")

    @classmethod
    def load(cls, path: str | Path = DEFAULT_PATH) -> "SearchSpace":
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls(raw["hyperparameters"], raw.get("fixed"))

    @property
    def names(self) -> list[str]:
        return list(self.spec)

    def describe(self, blind: bool = False) -> str:
        """Human-readable search space for LLM prompts. Blind mode uses x1..x5 and omits
        descriptions so that nothing reveals what each dimension is."""
        lines = []
        for name, p in self.spec.items():
            key = p["blind_name"] if blind else name
            if p["type"] == "categorical":
                rng = f"one of {p['choices']}"
            else:
                rng = f"{p['type']} in [{p['low']:g}, {p['high']:g}]"
                if p.get("log"):
                    rng += ", log scale"
                if p.get("zero_prob"):
                    rng += ", or exactly 0"
            desc = "" if blind or "description" not in p else f": {p['description']}"
            lines.append(f"- {key} ({rng}){desc}")
        return "\n".join(lines)

    def to_blind(self, config: Config) -> Config:
        """Rename known keys to x1..x5. Unknown keys (from an invalid proposal) are kept."""
        return {self.spec[k]["blind_name"] if k in self.spec else k: v
                for k, v in config.items()}

    def output_schema(self, blind: bool = False) -> dict:
        """JSON schema for structured LLM output: one property per hyper-parameter.
        Categorical values are enums. Numeric bounds are deliberately NOT encoded: the API
        does not enforce min/max, and out-of-range proposals should stay measurable as
        "invalid_proposal" failures."""
        props = {}
        for name, p in self.spec.items():
            key = p["blind_name"] if blind else name
            if p["type"] == "categorical":
                kind = "integer" if all(isinstance(c, int) for c in p["choices"]) else "string"
                props[key] = {"type": kind, "enum": list(p["choices"])}
            else:
                props[key] = {"type": "integer" if p["type"] == "int" else "number"}
        return {"type": "object", "properties": props,
                "required": list(props), "additionalProperties": False}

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
            if isinstance(v, bool):
                raise InvalidConfig(f"{name}={v!r} is not numeric")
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
