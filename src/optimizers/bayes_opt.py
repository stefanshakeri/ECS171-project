"""Bayesian optimization baseline: Tree-structured Parzen Estimator (Bergstra et al., 2011),
via Optuna's ask/tell interface.

Design decisions (see report):
  - Same search space as every other method: the TPE distributions are built from
    configs/search_space.yaml, including the "exactly 0" point mass for l2_penalty, which
    is modelled as a conditional on/off switch (`<name>_on`), mirroring random search.
  - Failed trials are reported to TPE with their logged score (0.0), so BO learns to avoid
    diverging regions exactly as the best-so-far metric penalizes them. BO therefore sees
    configs + score (+ an implicit failed flag), but no error text or loss curve: it is the
    non-LLM counterpart of llm_flag, not of llm_error.
  - n_startup_trials=10 (Optuna's default, one third of the 30-trial budget): the first 10
    proposals are random, after which the TPE model is used.
  - Univariate TPE (Optuna's default), seeded with the run seed for reproducibility.
"""
from __future__ import annotations

import optuna

from .base import Optimizer


class BayesOpt(Optimizer):
    def __init__(self, space, seed, n_startup: int = 10, **kwargs):
        super().__init__(space, seed)
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self.n_startup = n_startup
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=n_startup)
        self.study = optuna.create_study(direction="maximize", sampler=sampler)
        self._pending = None
        self.last_call = {}

    def propose(self, history):
        if self._pending is not None:  # report the outcome of the previous proposal
            if len(history) != len(self.study.trials):
                raise RuntimeError("history is out of sync with the BO study")
            self.study.tell(self._pending, history[-1].result.val_acc)
        self._pending = self.study.ask()
        phase = "startup" if len(history) < self.n_startup else "tpe"
        self.last_call = {"bo_phase": phase}
        return self._suggest(self._pending)

    def _suggest(self, t: optuna.Trial) -> dict:
        cfg = {}
        for name, p in self.space.spec.items():
            if p["type"] == "categorical":
                cfg[name] = t.suggest_categorical(name, p["choices"])
            elif p.get("zero_prob") and not t.suggest_categorical(f"{name}_on", [True, False]):
                cfg[name] = 0.0
            elif p["type"] == "int":
                cfg[name] = t.suggest_int(name, p["low"], p["high"], log=p.get("log", False))
            else:
                cfg[name] = t.suggest_float(name, p["low"], p["high"], log=p.get("log", False))
        return cfg
