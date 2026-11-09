"""End-to-end runner tests on small synthetic data (no downloads, no API key)."""
import json

import pytest
import yaml

torch = pytest.importorskip("torch")
from torch.utils.data import TensorDataset  # noqa: E402

from src.logging_utils import read_run  # noqa: E402
from src.optimizers import METHODS  # noqa: E402
from src.run_experiment import DEFAULT_CONFIG, main, run, summarize_run  # noqa: E402
from src.search_space import SearchSpace  # noqa: E402
from src.train import invalid_proposal_result  # noqa: E402
from src.trial import TrialResult  # noqa: E402
from tests.test_llm_optimizer import FakeClient  # noqa: E402

GOOD = {"learning_rate": 0.1, "hidden_units": 32, "batch_size": 100,
        "l2_penalty": 0.0, "activation": "tanh"}


@pytest.fixture(scope="module")
def cfg():
    return yaml.safe_load(open(DEFAULT_CONFIG))


@pytest.fixture(scope="module")
def splits():
    g = torch.Generator().manual_seed(0)
    protos = torch.rand(10, 784, generator=g)

    def make(n):
        y = torch.randint(0, 10, (n,), generator=g)
        return TensorDataset((protos[y] + 0.3 * torch.randn(n, 784, generator=g)).clamp(0, 1), y)
    return make(600), make(200), make(200)


def ok(acc):
    return TrialResult(val_acc=acc, failed=False, observed_val_acc=acc)


def test_summarize_run_metrics():
    rs = [invalid_proposal_result("x"), ok(0.5), ok(0.4),
          TrialResult(0.0, True, failure_type="diverged"), ok(0.9), ok(0.8)]
    s = summarize_run(rs, [1, 5, 10])
    assert s["best_so_far"] == [0.0, 0.5, 0.5, 0.5, 0.9, 0.9]
    assert s["best_val_at"] == {"1": 0.0, "5": 0.9}       # 10 > n_trials: omitted
    assert (s["best_trial"], s["best_val_acc"]) == (5, 0.9)
    assert (s["n_failed"], s["last_failed_trial"]) == (2, 4)
    assert s["pct_failed"] == pytest.approx(100 * 2 / 6)
    assert s["failures_by_type"] == {"invalid_proposal": 1, "diverged": 1}


def test_summarize_run_all_failed():
    s = summarize_run([invalid_proposal_result("x")] * 3, [])
    assert s["best_trial"] is None and s["best_val_acc"] is None and s["last_failed_trial"] == 3


def test_random_run_writes_complete_log(cfg, splits, tmp_path):
    final = run("random", "mnist", 0, trials=4, cfg=cfg, epochs=1, out_dir=tmp_path,
                splits=splits, verbose=False)
    trials, fin = read_run(tmp_path / "mnist_random_seed0.jsonl")
    assert [t["trial"] for t in trials] == [1, 2, 3, 4]
    assert fin == json.loads(json.dumps(fin)) and fin["type"] == "final"
    assert fin["best_so_far"] == [t["best_so_far"] for t in trials]
    assert "prompt" not in trials[0] and "input_tokens" not in fin
    if final["best_trial"] is not None:
        assert 0 < fin["test_acc"] <= 1
        assert fin["best_config"] == trials[fin["best_trial"] - 1]["config"]


def test_runs_are_reproducible(cfg, splits, tmp_path):
    a = run("random", "mnist", 7, 3, cfg, 1, tmp_path / "a", splits, verbose=False)
    b = run("random", "mnist", 7, 3, cfg, 1, tmp_path / "b", splits, verbose=False)
    for k in ("best_so_far", "best_config", "test_acc"):
        assert a[k] == b[k]


def test_llm_run_counts_bad_replies_as_trials(cfg, splits, tmp_path):
    space = SearchSpace.load()

    class Scripted(FakeClient):
        replies = iter(["not json", json.dumps({**GOOD, "learning_rate": 99.0}), json.dumps(GOOD)])

        def _create(self, **kw):
            self.text = next(self.replies)
            return super()._create(**kw)

    opt = METHODS["llm_error"](space, seed=0, dataset="mnist", total_trials=3, client=Scripted())
    final = run("llm_error", "mnist", 0, 3, cfg, 1, tmp_path, splits, optimizer=opt,
                space=space, verbose=False)
    trials, fin = read_run(tmp_path / "mnist_llm_error_seed0.jsonl")
    assert [t["failure_type"] for t in trials] == ["invalid_proposal", "invalid_proposal", None]
    assert trials[0]["config"] == {} and trials[1]["config"]["learning_rate"] == 99.0
    assert trials[2]["prompt"].count("failed=yes") == 2          # LLM saw both failures
    assert all(t["served_model"] == "claude-opus-5-5" and t["input_tokens"] == 500 for t in trials)
    assert fin["input_tokens"] == 1500 and fin["last_failed_trial"] == 2
    assert final["best_trial"] == 3 and fin["run_config"]["llm"]["model"] == "claude-opus-5-5"


def test_cli_parses(monkeypatch):
    from src import run_experiment
    seen = {}
    monkeypatch.setattr(run_experiment, "run", lambda *a, **k: seen.update(a=a, k=k))
    main(["--method", "random", "--dataset", "fashion_mnist", "--seed", "3"])
    assert seen["a"] == ("random", "fashion_mnist", 3) and seen["k"]["trials"] == 30
