"""LLM proposer (PROJECT_PLAN §7). `mode` controls what the LLM sees:
    flag  - configs, val acc, failed flag
    error - flag + error message + loss-curve summary
    blind - error, but hyper-parameters renamed x1..x5 and the dataset unnamed

Each trial is one independent, single-turn request: the full history is re-rendered into
the prompt every time, so the LLM's "memory" is exactly what the prompt shows.

API notes (Claude, via the official `anthropic` SDK):
  - Replies are constrained to JSON with structured outputs (output_config.format), using a
    schema built from the search space.
  - Sampling parameters (temperature/top_p) are rejected by current Claude models, so the
    fixed knob is `effort` instead (recorded in every log line).
  - Rate limits / 5xx / connection errors are retried by the SDK with exponential backoff
    (`max_retries`). A retry is NOT a new trial.
  - Optional server-side refusal fallback (`fallbacks: default`). The model that actually
    answered is logged as `served_model`, so a fallback is visible in the results.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from ..search_space import InvalidConfig
from ..train import summarize_loss_curve
from ..trial import Trial
from .base import Optimizer

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"
MODES = ("flag", "error", "blind")
DATASET_NAMES = {"mnist": "MNIST", "fashion_mnist": "Fashion-MNIST"}
FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _fmt_value(v: Any) -> Any:
    if isinstance(v, float):
        return float(f"{v:.4g}")
    return v


class LLMOptimizer(Optimizer):
    def __init__(self, space, seed, mode: str, dataset: str,
                 model: str = "claude-opus-5-5", effort: str = "medium",
                 max_tokens: int = 16000, max_retries: int = 5,
                 fallbacks: str | None = "default", total_trials: int = 30,
                 client=None, **kwargs):
        super().__init__(space, seed)
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.blind = mode == "blind"
        self.dataset = dataset
        self.model = model
        self.effort = effort
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.fallbacks = fallbacks
        self.total_trials = total_trials
        self._client = client  # injectable for tests; created lazily otherwise
        self.system_prompt = (PROMPT_DIR / "system.txt").read_text().strip()
        self.template = (PROMPT_DIR / f"{mode}.txt").read_text().strip()
        self.schema = space.output_schema(blind=self.blind)
        # Real names -> blind names, longest first, for scrubbing error messages.
        self._scrub = sorted(((n, p["blind_name"]) for n, p in space.spec.items()),
                             key=lambda t: -len(t[0]))
        # Filled by propose(); the runner logs it with each trial.
        self.last_call: dict[str, Any] = {}

    # ------------------------------------------------------------------ prompt

    @property
    def client(self):
        if self._client is None:
            import anthropic
            from dotenv import load_dotenv
            load_dotenv()  # ANTHROPIC_API_KEY from .env, if present
            self._client = anthropic.Anthropic(max_retries=self.max_retries)
        return self._client

    def _scrub_names(self, text: str) -> str:
        """Blind mode: replace real hyper-parameter names in free text (error messages)."""
        for real, blind in self._scrub:
            text = re.sub(rf"\b{re.escape(real)}\b", blind, text)
        return text

    def _history_line(self, t: Trial) -> str:
        r = t.result
        if t.config:
            cfg = self.space.to_blind(t.config) if self.blind else t.config
            cfg_str = json.dumps({k: _fmt_value(v) for k, v in cfg.items()}, default=str)
        else:
            cfg_str = "(no configuration: reply could not be parsed)"
        parts = [f"#{t.trial}: {cfg_str}", f"val_acc={r.val_acc:.4f}",
                 f"failed={'yes' if r.failed else 'no'}"]
        if self.mode in ("error", "blind"):
            if r.failed and r.error:
                err = self._scrub_names(r.error) if self.blind else r.error
                parts.append(f'error="{err}"')
            parts.append(summarize_loss_curve(r.loss_curve,
                                              diverged=r.failure_type == "diverged"))
        return " | ".join(parts)

    def render_prompt(self, history: list[Trial]) -> str:
        lines = "\n".join(self._history_line(t) for t in history) or "(none yet)"
        return self.template.format(
            dataset=DATASET_NAMES.get(self.dataset, self.dataset),
            search_space=self.space.describe(blind=self.blind),
            history=lines,
            trials_left=self.total_trials - len(history),
            total_trials=self.total_trials,
        )

    # ------------------------------------------------------------------ API call

    def call_llm(self, prompt: str):
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system_prompt,
            messages=[{"role": "user", "content": prompt}],
            output_config={"effort": self.effort,
                           "format": {"type": "json_schema", "schema": self.schema}},
        )
        if self.fallbacks:
            kwargs.update(betas=[FALLBACK_BETA], fallbacks=self.fallbacks)
        return self.client.beta.messages.create(**kwargs)

    # ------------------------------------------------------------------ parsing

    def parse(self, response) -> dict:
        """Extract the config dict from the response. Raises InvalidConfig (-> logged as an
        "invalid_proposal" failed trial) on refusal, truncation, or unparseable output.
        Range checks happen later, in train.evaluate_proposal."""
        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise InvalidConfig(f"LLM refused (category={category})")
        if response.stop_reason == "max_tokens":
            raise InvalidConfig("LLM reply truncated at max_tokens")
        text = next((b.text for b in response.content if b.type == "text"), None)
        if not text:
            raise InvalidConfig("LLM reply contained no text")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise InvalidConfig(f"reply is not valid JSON: {e}") from None
        if not isinstance(data, dict):
            raise InvalidConfig(f"reply is not a JSON object: {text[:100]}")
        return self.space.from_blind(data) if self.blind else data

    # ------------------------------------------------------------------ main hook

    def propose(self, history: list[Trial]) -> dict:
        prompt = self.render_prompt(history)
        self.last_call = {"prompt": prompt, "llm_model": self.model, "effort": self.effort}
        response = self.call_llm(prompt)  # API/auth errors propagate: they are not trials
        text = next((b.text for b in response.content if b.type == "text"), None)
        usage = response.usage
        self.last_call.update(
            response=text,
            served_model=response.model,
            stop_reason=response.stop_reason,
            request_id=getattr(response, "_request_id", None),
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_input_tokens=getattr(usage, "cache_read_input_tokens", None) or 0,
        )
        return self.parse(response)
