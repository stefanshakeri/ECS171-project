"""Tests for the TPE Bayesian-optimization baseline (no training: synthetic objective)."""
import math

from src.optimizers import METHODS
from src.optimizers.bayes_opt import BayesOpt
from src.search_space import SearchSpace
from src.trial import Trial, TrialResult

SPACE = SearchSpace.load()


def _objective(cfg):
    """Synthetic objective: best near learning_rate = 0.05, fails above 2."""
    lr = cfg["learning_rate"]
    if lr > 2.0:
        return TrialResult(val_acc=0.0, failed=True, failure_type="diverged")
    return TrialResult(val_acc=1.0 - abs(math.log10(lr) - math.log10(0.05)) / 5, failed=False)


def _run(seed, n=30):
    opt = BayesOpt(SPACE, seed=seed)
    history = []
    for t in range(1, n + 1):
        cfg = SPACE.validate(opt.propose(history))  # raises if out of the search space
        history.append(Trial(t, cfg, _objective(cfg)))
    return history


def test_registered():
    assert METHODS["bo_tpe"] is BayesOpt


def test_proposals_valid_and_cover_zero_l2():
    history = _run(seed=0)
    assert len(history) == 30
    l2 = [h.config["l2_penalty"] for h in history]
    assert any(v == 0.0 for v in l2) and any(v > 0 for v in l2)


def test_deterministic_given_seed():
    a = [h.config for h in _run(seed=3)]
    b = [h.config for h in _run(seed=3)]
    c = [h.config for h in _run(seed=4)]
    assert a == b
    assert a != c


def test_model_phase_uses_history():
    """After the 10 random startup trials, TPE should concentrate learning rates near
    the optimum (and away from the failing region) far more than the random phase."""
    history = _run(seed=1)
    dist = lambda h: abs(math.log10(h.config["learning_rate"]) - math.log10(0.05))
    startup = sum(dist(h) for h in history[:10]) / 10
    model = sum(dist(h) for h in history[20:]) / 10
    assert model < startup
    assert sum(h.result.failed for h in history[20:]) <= sum(h.result.failed for h in history[:10])
