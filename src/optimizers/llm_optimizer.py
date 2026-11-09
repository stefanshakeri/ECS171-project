"""LLM proposer. mode controls what the LLM sees (PROJECT_PLAN §7):
    flag  - configs, val acc, failed flag
    error - flag + error message + loss-curve summary
    blind - error, but hyper-parameters renamed x1..x5 and the dataset unnamed
"""
from __future__ import annotations

from pathlib import Path

from .base import Optimizer

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"
MODES = ("flag", "error", "blind")


class LLMOptimizer(Optimizer):
    def __init__(self, space, seed, mode: str, dataset: str, model: str = "TODO",
                 temperature: float = 0.7, max_retries: int = 5, **kwargs):
        super().__init__(space, seed)
        assert mode in MODES, mode
        self.mode = mode
        self.dataset = dataset
        self.model = model
        self.temperature = temperature
        self.max_retries = max_retries
        self.system_prompt = (PROMPT_DIR / "system.txt").read_text()
        self.template = (PROMPT_DIR / f"{mode}.txt").read_text()
        self.last_prompt: str | None = None    # logged by the runner for auditing
        self.last_response: str | None = None

    def render_prompt(self, history) -> str:
        """Fill the mode's template with the search space and trial history.
        Blind mode: use space.to_blind() names and omit the dataset name.
        TODO: implement."""
        raise NotImplementedError

    def call_llm(self, prompt: str) -> str:
        """Call the LLM (API key from .env: LLM_API_KEY), retry with backoff on rate limits.
        A retry is NOT a new trial. TODO: implement."""
        raise NotImplementedError

    def parse(self, response: str) -> dict:
        """Parse the JSON reply; in blind mode map x1..x5 back with space.from_blind().
        Do not range-check here; the runner validates via train.evaluate_proposal so invalid
        proposals become failed trials. If the reply is not parseable JSON, raise
        search_space.InvalidConfig so the runner logs it as an "invalid_proposal" failure.
        TODO: implement."""
        raise NotImplementedError

    def propose(self, history):
        self.last_prompt = self.render_prompt(history)
        self.last_response = self.call_llm(self.last_prompt)
        return self.parse(self.last_response)
