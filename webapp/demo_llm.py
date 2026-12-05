"""The experiment's LLM optimizer, with two additions that only exist for teaching:

1. The reply also carries a short `rationale` (one or two sentences) so visitors can read
   why Claude picked a configuration. The experiment never asks for this, because the
   extra text could change what the model proposes. The page says so.
2. Claude's thinking is returned as a summary (`display: "summarized"`) when the model
   thinks before answering. This only changes what is visible, not what the model does or
   what it costs.

Everything else (prompt templates, history format, model, effort, fallbacks, validation)
is inherited unchanged from src/optimizers/llm_optimizer.py.
"""
from __future__ import annotations

from typing import Any

from src.optimizers.llm_optimizer import FALLBACK_BETA, LLMOptimizer

RATIONALE_INSTRUCTION = (
    "\nThis run is shown live to students. In addition to the configuration, include a "
    '"rationale" field: one or two plain-language sentences explaining why you chose it.'
)


class DemoLLMOptimizer(LLMOptimizer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.system_prompt = self.system_prompt + RATIONALE_INSTRUCTION
        schema = dict(self.schema)
        schema["properties"] = {**schema["properties"], "rationale": {"type": "string"}}
        schema["required"] = [*schema["required"], "rationale"]
        self.schema = schema
        self._last_response = None

    def call_llm(self, prompt: str):
        kwargs: dict[str, Any] = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system_prompt,
            messages=[{"role": "user", "content": prompt}],
            thinking={"type": "adaptive", "display": "summarized"},
            output_config={"effort": self.effort,
                           "format": {"type": "json_schema", "schema": self.schema}},
        )
        if self.fallbacks:
            kwargs.update(betas=[FALLBACK_BETA], fallbacks=self.fallbacks)
        self._last_response = self.client.beta.messages.create(**kwargs)
        return self._last_response

    def parse(self, response) -> dict:
        data = super().parse(response)
        rationale = data.pop("rationale", None)
        self.last_call["rationale"] = rationale if isinstance(rationale, str) else None
        return data

    def propose(self, history):
        self._last_response = None
        try:
            return super().propose(history)
        finally:
            resp = self._last_response
            if resp is not None:
                thinking = [getattr(b, "thinking", "") or "" for b in resp.content
                            if getattr(b, "type", None) == "thinking"]
                self.last_call["thinking"] = "\n\n".join(t for t in thinking if t) or None
