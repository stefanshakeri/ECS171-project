"""Training + failed-trial rule (PROJECT_PLAN §6). Uses small synthetic data, so it
needs torch but not the downloaded datasets."""
import random

import pytest

torch = pytest.importorskip("torch")
from torch.utils.data import TensorDataset  # noqa: E402

from src.model import build_mlp  # noqa: E402
from src.search_space import SearchSpace  # noqa: E402
from src.train import FAILED_VAL_ACC, evaluate_proposal, train_and_evaluate  # noqa: E402

GOOD = {"learning_rate": 0.1, "hidden_units": 32, "batch_size": 20,
        "l2_penalty": 0.0, "activation": "tanh"}


@pytest.fixture(scope="module")
def data():
    """Easy 10-class problem: each class is a noisy copy of its own random prototype."""
    g = torch.Generator().manual_seed(0)
    protos = torch.rand(10, 784, generator=g)

    def make(n):
        y = torch.randint(0, 10, (n,), generator=g)
        X = (protos[y] + 0.3 * torch.randn(n, 784, generator=g)).clamp(0, 1)
        return TensorDataset(X, y)
    return make(1000), make(300)


def test_mlp_output_shape():
    assert build_mlp(hidden_units=32, activation="tanh")(torch.zeros(4, 784)).shape == (4, 10)


def test_good_config_succeeds(data):
    r = train_and_evaluate(GOOD, *data, epochs=2, seed=0)
    assert not r.failed and r.failure_type is None and r.error is None
    assert r.val_acc == r.observed_val_acc > 0.5
    assert len(r.loss_curve) == 2 and r.train_time_s > 0


def test_training_is_seeded(data):
    a = train_and_evaluate(GOOD, *data, epochs=1, seed=3)
    b = train_and_evaluate(GOOD, *data, epochs=1, seed=3)
    assert a.loss_curve == b.loss_curve and a.val_acc == b.val_acc


def test_divergence_fails(data):
    # Cross-entropy stays finite even for huge logits, so force a genuine NaN loss.
    X, y = data[0].tensors
    X = X.clone()
    X[500:] = float("nan")
    r = train_and_evaluate(GOOD, TensorDataset(X, y), data[1], epochs=2, seed=0)
    assert r.failed and r.failure_type == "diverged"
    assert r.val_acc == FAILED_VAL_ACC and r.error.startswith("diverged:")
    assert all(map(lambda v: v == v and abs(v) != float("inf"), r.loss_curve))  # finite only


def test_below_chance_fails(data):
    r = train_and_evaluate(GOOD, *data, epochs=1, seed=0, failure_threshold=1.01)
    assert r.failed and r.failure_type == "below_chance"
    assert r.val_acc == FAILED_VAL_ACC and r.observed_val_acc > 0.5  # measured acc is kept


def test_exception_fails(data):
    r = train_and_evaluate({**GOOD, "activation": "swish"}, *data, epochs=1, seed=0)
    assert r.failed and r.failure_type == "exception" and "KeyError" in r.error


def test_invalid_proposal_fails_without_training(data):
    space = SearchSpace.load()
    raw = {**GOOD, "learning_rate": 100.0}
    config, r = evaluate_proposal(raw, space, *data, epochs=1, seed=0)
    assert config == raw
    assert r.failed and r.failure_type == "invalid_proposal"
    assert r.error.startswith("invalid proposal:") and r.loss_curve == []


def test_random_proposals_never_raise(data):
    space = SearchSpace.load()
    rng = random.Random(0)
    for _ in range(5):
        _, r = evaluate_proposal(space.sample(rng), space, *data, epochs=1, seed=0)
        assert r.failed in (True, False)


def test_high_loss_fails_but_keeps_accuracy(data):
    # Force the rule with a tiny cap: any real loss exceeds it.
    r = train_and_evaluate(GOOD, *data, epochs=1, seed=0, max_train_loss=1e-9)
    assert r.failed and r.failure_type == "high_loss"
    assert r.val_acc == FAILED_VAL_ACC and r.observed_val_acc > 0.5
    assert "worse than uniform guessing" in r.error


def test_blown_up_loss_is_caught_by_default(data):
    # Huge LR: cross-entropy stays finite (no NaN) but the loss explodes past ln(10).
    r = train_and_evaluate({**GOOD, "learning_rate": 1e30}, *data, epochs=2, seed=0)
    assert r.failed and r.failure_type == "high_loss" and r.loss_curve[-1] > 2.31


def test_below_chance_takes_precedence(data):
    r = train_and_evaluate(GOOD, *data, epochs=1, seed=0, failure_threshold=1.01,
                           max_train_loss=1e-9)
    assert r.failure_type == "below_chance"


def test_good_config_passes_loss_rule(data):
    r = train_and_evaluate(GOOD, *data, epochs=2, seed=0)
    assert not r.failed and r.loss_curve[-1] < 2.302585
