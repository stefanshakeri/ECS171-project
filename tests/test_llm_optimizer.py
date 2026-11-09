"""LLM optimizer tests with a fake client: no API key or network needed."""
import json
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")

from src.optimizers import METHODS  # noqa: E402
from src.search_space import InvalidConfig, SearchSpace  # noqa: E402
from src.train import invalid_proposal_result, summarize_loss_curve  # noqa: E402
from src.trial import Trial, TrialResult  # noqa: E402

CFG = {"learning_rate": 0.05, "hidden_units": 256, "batch_size": 100,
       "l2_penalty": 1e-6, "activation": "tanh"}


class FakeClient:
    def __init__(self, text='{}', stop_reason="end_turn"):
        self.text, self.stop_reason, self.calls = text, stop_reason, []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="thinking", thinking=""),
                     SimpleNamespace(type="text", text=self.text)],
            stop_reason=self.stop_reason, stop_details=None, model=kwargs["model"],
            usage=SimpleNamespace(input_tokens=500, output_tokens=80,
                                  cache_read_input_tokens=0),
            _request_id="req_test")


@pytest.fixture
def space():
    return SearchSpace.load()


@pytest.fixture
def history():
    ok = TrialResult(val_acc=0.9712, failed=False, observed_val_acc=0.9712,
                     loss_curve=[2.30, 0.81, 0.41])
    div = TrialResult(val_acc=0.0, failed=True, failure_type="diverged",
                      error="diverged: training loss became nan at epoch 2, batch 9",
                      loss_curve=[2.30])
    bad = invalid_proposal_result("learning_rate=100.0 outside [0.001, 10.0]")
    return [Trial(1, CFG, ok), Trial(2, {**CFG, "learning_rate": 8.0}, div),
            Trial(3, {**CFG, "learning_rate": 100.0}, bad), Trial(4, {}, invalid_proposal_result("x"))]


def make(mode, space, client=None, dataset="mnist"):
    return METHODS[f"llm_{mode}"](space, seed=0, dataset=dataset, total_trials=30,
                                  client=client or FakeClient())


def test_flag_prompt_shows_only_scores_and_flag(space, history):
    p = make("flag", space).render_prompt(history)
    assert "MNIST" in p and "learning_rate" in p and "failed=yes" in p
    assert "error=" not in p and "loss:" not in p
    assert "26 of 30 trials remain" in p


def test_error_prompt_adds_errors_and_loss(space, history):
    p = make("error", space).render_prompt(history)
    assert 'error="diverged:' in p and "loss: 2.30 -> 0.41 over 3 epochs" in p
    assert "loss: 2.30 -> NaN at epoch 2" in p


def test_blind_prompt_leaks_no_names(space, history):
    p = make("blind", space, dataset="fashion_mnist").render_prompt(history)
    for word in [*space.names, "MNIST", "Fashion", "SGD", "learning rate"]:
        assert word not in p, word
    assert "x1" in p and 'error="invalid proposal: x1=100.0' in p


def test_request_shape(space):
    fc = FakeClient(json.dumps(CFG))
    opt = make("flag", space, fc)
    opt.propose([])
    req = fc.calls[0]
    assert req["model"] == "claude-opus-5-5" and "temperature" not in req
    assert req["output_config"]["effort"] == "medium"
    schema = req["output_config"]["format"]["schema"]
    assert set(schema["required"]) == set(space.names)
    assert schema["properties"]["activation"]["enum"] == ["sigmoid", "tanh"]
    assert req["fallbacks"] == "default" and req["betas"] == ["server-side-fallback-2026-07-01"]
    assert opt.last_call["input_tokens"] == 500 and opt.last_call["served_model"] == "claude-opus-5-5"


def test_blind_round_trip(space):
    fc = FakeClient(json.dumps(space.to_blind(CFG)))
    assert make("blind", space, fc).propose([]) == CFG
    assert set(fc.calls[0]["output_config"]["format"]["schema"]["properties"]) == {
        "x1", "x2", "x3", "x4", "x5"}


@pytest.mark.parametrize("text,stop", [("not json", "end_turn"), ("[1, 2]", "end_turn"),
                                       ("", "end_turn"), (json.dumps(CFG), "refusal"),
                                       ('{"learning', "max_tokens")])
def test_bad_replies_raise_invalid_config(space, text, stop):
    with pytest.raises(InvalidConfig):
        make("error", space, FakeClient(text, stop)).propose([])


def test_out_of_range_is_left_for_the_runner(space):
    """parse() must not range-check: that is evaluate_proposal's job."""
    raw = {**CFG, "learning_rate": 100.0}
    assert make("flag", space, FakeClient(json.dumps(raw))).propose([]) == raw


@pytest.mark.parametrize("curve,div,expected", [
    ([], False, "loss: no completed epochs"),
    ([0.5], False, "loss: 0.50 after 1 epoch"),
    ([2.3, 1.0, 0.4], False, "loss: 2.30 -> 0.40 over 3 epochs, monotone decreasing"),
    ([2.3, 5.0, 40.0], False, "loss: 2.30 -> 40.00 over 3 epochs, monotone increasing"),
    ([2.3, 0.4, 0.9], False, "loss: 2.30 -> 0.90 over 3 epochs, decreasing overall, non-monotone"),
    ([], True, "loss: NaN at epoch 1"),
    ([2.3, 1.1], True, "loss: 2.30 -> 1.10 -> NaN at epoch 3"),
])
def test_summarize_loss_curve(curve, div, expected):
    assert summarize_loss_curve(curve, diverged=div) == expected
