"""Web demo tests: synthetic data and a fake Claude client, so no download, key or cost."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
torch = pytest.importorskip("torch")

from fastapi.testclient import TestClient  # noqa: E402
from torch.utils.data import TensorDataset  # noqa: E402

from src.data import Splits  # noqa: E402
from webapp import recordings  # noqa: E402
from webapp.app import create_app  # noqa: E402
from webapp.demo_llm import DemoLLMOptimizer  # noqa: E402
from webapp.engine import Runner  # noqa: E402
from webapp.settings import Settings  # noqa: E402

GOOD = {"learning_rate": 0.1, "hidden_units": 32, "batch_size": 20, "l2_penalty": 0.0,
        "activation": "tanh"}


class FakeData:
    def get(self, dataset, train_size):
        g = torch.Generator().manual_seed(0)

        def ds(n):
            y = torch.arange(n) % 10
            X = torch.rand(n, 784, generator=g) * 0.2
            X[torch.arange(n), y * 70] = 1.0   # one bright pixel per class: easy to learn
            return TensorDataset(X, y)
        return Splits(ds(train_size), ds(200), ds(200))


class FakeClient:
    def __init__(self, reply):
        self.reply, self.calls = reply, []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            content=[SimpleNamespace(type="thinking", thinking="Start from a safe default."),
                     SimpleNamespace(type="text", text=json.dumps(self.reply))],
            stop_reason="end_turn", stop_details=None, model=kwargs["model"],
            usage=SimpleNamespace(input_tokens=900, output_tokens=120, cache_read_input_tokens=0),
            _request_id="req_test")


def settings(**kw):
    base = dict(data_dir=Path("data"), llm_available=True, access_code="", max_trials=5,
                max_epochs=2, train_sizes=(300,), llm_daily_calls=50, llm_runs_per_ip_hour=5,
                max_concurrent_jobs=1, torch_threads=1, allow_download=False)
    base.update(kw)
    return Settings(**base)


def make_client(reply=None, **kw):
    fakes = []

    def factory(space, seed, dataset, total_trials, mode):
        fc = FakeClient(reply or {**GOOD, "rationale": "A moderate learning rate is safe."})
        fakes.append(fc)
        return DemoLLMOptimizer(space, seed=seed, mode=mode, dataset=dataset,
                                total_trials=total_trials, client=fc)
    runner = Runner(settings(**kw), data=FakeData(), llm_factory=factory,
                    llm_cfg={"model": "claude-opus-5-5"})
    return TestClient(create_app(runner)), fakes


def events(client, url):
    out = []
    with client.stream("GET", url) as r:
        assert r.status_code == 200
        for line in r.iter_lines():
            if line.startswith("data: "):
                out.append(json.loads(line[6:]))
    return out


def test_config_and_index():
    c, _ = make_client()
    cfg = c.get("/api/config").json()
    assert cfg["llm_available"] and cfg["limits"]["max_trials"] == 5
    assert set(cfg["search_space"]) == set(GOOD)
    assert "Tuning with an LLM" in c.get("/").text
    assert c.get("/static/app.js").status_code == 200


def test_train_stream_reports_progress_and_result():
    c, _ = make_client()
    ev = events(c, "/api/train/stream?learning_rate=0.1&hidden_units=32&batch_size=20"
                   "&activation=tanh&epochs=2&train_size=300")
    kinds = [e["type"] for e in ev]
    assert kinds[0] == "status" and kinds[-1] == "done" and "progress" in kinds
    done = ev[-1]
    assert done["failed"] is False and len(done["loss_curve"]) == 2


def test_train_stream_rejects_out_of_range_config():
    c, _ = make_client()
    ev = events(c, "/api/train/stream?learning_rate=50&train_size=300&epochs=1")
    assert ev == [{"type": "fatal", "message": ev[0]["message"]}]
    assert "outside" in ev[0]["message"]


def test_race_with_llm_streams_prompt_reply_and_summary():
    c, fakes = make_client()
    ev = events(c, "/api/race/stream?trials=2&epochs=1&train_size=300&llm=true")
    kinds = [e["type"] for e in ev]
    assert kinds.count("trial_end") == 4 and kinds[-1] == "done"
    reply = next(e for e in ev if e["type"] == "llm_reply")
    assert reply["rationale"] == "A moderate learning rate is safe."
    assert reply["thinking"] == "Start from a safe default."
    assert reply["cost"] == pytest.approx((900 * 4 + 120 * 20) / 1e6)
    prompt = next(e for e in ev if e["type"] == "llm_prompt")
    assert "2 of 2 trials remain" in prompt["prompt"]
    # The request asks for a rationale and a thinking summary; the config still validates.
    req = fakes[0].calls[0]
    schema = req["output_config"]["format"]["schema"]
    assert "rationale" in schema["required"] and req["thinking"]["display"] == "summarized"
    llm_trials = [e for e in ev if e["type"] == "trial_end" and e["lane"] == "llm"]
    assert all("rationale" not in e["config"] for e in llm_trials)
    summary = ev[-1]["summary"]
    assert summary["llm"]["tokens"]["input"] == 1800
    assert summary["random"]["n_trials"] == 2


def test_invalid_llm_proposal_is_a_failed_trial():
    c, _ = make_client(reply={**GOOD, "learning_rate": 99.0, "rationale": "Go big."})
    ev = events(c, "/api/race/stream?trials=1&epochs=1&train_size=300&llm=true")
    end = next(e for e in ev if e["type"] == "trial_end" and e["lane"] == "llm")
    assert end["failed"] and end["failure_type"] == "invalid_proposal"


def test_access_code_and_limits():
    c, _ = make_client(access_code="secret")
    bad = events(c, "/api/race/stream?trials=1&epochs=1&train_size=300&llm=true&code=nope")
    assert bad[0]["type"] == "fatal" and "access code" in bad[0]["message"]
    ok = events(c, "/api/race/stream?trials=1&epochs=1&train_size=300&llm=true&code=secret")
    assert ok[-1]["type"] == "done"

    c, _ = make_client(llm_runs_per_ip_hour=1)
    assert events(c, "/api/race/stream?trials=1&epochs=1&train_size=300")[-1]["type"] == "done"
    again = events(c, "/api/race/stream?trials=1&epochs=1&train_size=300")
    assert again[0]["type"] == "fatal" and "per hour" in again[0]["message"]

    c, _ = make_client(llm_daily_calls=1)
    short = events(c, "/api/race/stream?trials=2&epochs=1&train_size=300")
    assert short[0]["type"] == "fatal" and "calls left" in short[0]["message"]


def test_random_only_race_needs_no_key():
    c, _ = make_client(llm_available=False)
    blocked = events(c, "/api/race/stream?trials=1&epochs=1&train_size=300&llm=true")
    assert blocked[0]["type"] == "fatal"
    ev = events(c, "/api/race/stream?trials=2&epochs=1&train_size=300&llm=false")
    assert ev[-1]["type"] == "done" and set(ev[-1]["summary"]) == {"random"}


def test_recordings_are_listed_and_flag_old_rule():
    rows = recordings.listing()
    assert rows, "the shipped smoke/prelim recordings should be found"
    rec = recordings.catalog()["smoke-fashion_mnist-seed0-llm_blind"]
    flags = [t["fails_current_rule"] for t in rec["lanes"]["llm"]["trials"]]
    assert flags == [False, True, False]   # the loss-5.32 trial from the smoke test
    c, _ = make_client()
    assert c.get("/api/recordings/smoke-mnist-seed0-llm_error").json()["lanes"]["llm"]["trials"]
    assert c.get("/api/recordings/nope").status_code == 404


# ---------------------------------------------------------------- local browser version

def _local_client(monkeypatch, events, stop_reason="end_turn"):
    from types import SimpleNamespace as NS
    from webapp import local_artifact

    class Stream:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def __iter__(self):
            for t in events:
                yield NS(type="content_block_delta", delta=NS(type="text_delta", text=t))
        def get_final_message(self): return NS(model="claude-opus-5-5", stop_reason=stop_reason)

    fake = NS(beta=NS(messages=NS(stream=lambda **kw: Stream())))
    monkeypatch.setattr(local_artifact, "_client", fake)
    from fastapi.testclient import TestClient
    return TestClient(local_artifact.app)


def test_local_artifact_serves_page_with_shim(monkeypatch):
    c = _local_client(monkeypatch, [])
    html = c.get("/").text
    assert html.startswith("<!doctype html>") and 'src="local_claude.js"' in html
    assert "<title>Tuning with an LLM</title>" in html
    for path in ("app.js", "worker.js", "charts.js", "local_claude.js", "data/experiment.json"):
        assert c.get("/" + path).status_code == 200, path
    assert c.get("/api/local-config").json()["llm_available"] is True


def test_local_artifact_sample_streams_and_reports_refusal(monkeypatch):
    c = _local_client(monkeypatch, ['{"a":', ' 1}'])
    lines = [json.loads(l) for l in c.post("/api/sample", json={"input": "hi"}).text.splitlines()]
    assert lines[0] == {"text": '{"a":'} and lines[-1]["done"] and lines[-1]["text"] == '{"a": 1}'
    c = _local_client(monkeypatch, [], stop_reason="refusal")
    last = json.loads(c.post("/api/sample", json={"input": "hi"}).text.splitlines()[-1])
    assert last["error"] == "refused"
