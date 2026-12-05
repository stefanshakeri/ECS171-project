"""Web demo: watch an LLM tune a neural network's hyper-parameters.

    .venv/bin/uvicorn webapp.app:app --port 8000          # then open http://localhost:8000

API (all JSON, events as server-sent events):
  GET /api/config               what this server allows (limits, whether the LLM is on)
  GET /api/train/stream         train one configuration, streaming the loss curve
  GET /api/race/stream          random search vs. Claude, trial by trial
  GET /api/recordings           recorded runs that can be replayed without any cost
  GET /api/recordings/{id}      one recorded run
  GET /healthz                  liveness check for the host
"""
from __future__ import annotations

import asyncio
import hmac
import json
from pathlib import Path

import yaml
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.search_space import InvalidConfig

from . import recordings
from .engine import DATASETS, END_EVENTS, Job, Runner
from .settings import ROOT, load_settings

STATIC = Path(__file__).resolve().parent / "static"


def _llm_cfg() -> dict:
    with open(ROOT / "configs" / "experiment.yaml") as f:
        llm = dict(yaml.safe_load(f).get("llm") or {})
    llm["max_retries"] = min(int(llm.get("max_retries", 2)), 2)  # keep the page responsive
    return llm


def create_app(runner: Runner | None = None) -> FastAPI:
    settings = runner.settings if runner else load_settings()
    runner = runner or Runner(settings, llm_cfg=_llm_cfg())
    app = FastAPI(title="LLM hyper-parameter optimization demo", docs_url=None, redoc_url=None)
    app.state.runner = runner

    def client_ip(request: Request) -> str:
        fwd = request.headers.get("x-forwarded-for", "")
        return fwd.split(",")[0].strip() or (request.client.host if request.client else "?")

    def stream(job: Job, request: Request) -> StreamingResponse:
        async def events():
            try:
                while True:
                    if await request.is_disconnected():
                        break
                    ev = await asyncio.to_thread(job.next_event, 10.0)
                    if ev is None:
                        yield ": keep-alive\n\n"
                        continue
                    yield f"data: {json.dumps(ev, allow_nan=False)}\n\n"
                    if ev["type"] in END_EVENTS:
                        break
            finally:
                job.cancelled.set()  # closing the page stops the training
        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    def error_stream(message: str) -> StreamingResponse:
        async def events():
            yield f"data: {json.dumps({'type': 'fatal', 'message': message})}\n\n"
        return StreamingResponse(events(), media_type="text/event-stream")

    def check_common(dataset: str, epochs: int, train_size: int) -> str | None:
        if dataset not in DATASETS:
            return f"Unknown dataset {dataset!r}."
        if not 1 <= epochs <= settings.max_epochs:
            return f"Epochs must be between 1 and {settings.max_epochs}."
        if train_size not in settings.train_sizes:
            return f"Training size must be one of {list(settings.train_sizes)}."
        return None

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    @app.get("/api/config")
    def config():
        space = runner.space
        return {
            "llm_available": settings.llm_available,
            "access_code_required": bool(settings.access_code),
            "llm_model": runner.llm_cfg.get("model", "claude-opus-5-5"),
            "llm_effort": runner.llm_cfg.get("effort"),
            "llm_calls_left_today": runner.budget.calls_left() if settings.llm_available else 0,
            "limits": {"max_trials": settings.max_trials, "max_epochs": settings.max_epochs,
                       "train_sizes": list(settings.train_sizes),
                       "llm_runs_per_hour": settings.llm_runs_per_ip_hour},
            "search_space": space.spec,
            "fixed": space.fixed,
            "failure_rule": {"val_acc_threshold": 0.15, "max_train_loss": 2.302585},
        }

    @app.get("/api/train/stream")
    def train_stream(request: Request, dataset: str = "mnist",
                     learning_rate: float = 0.1, hidden_units: int = 128,
                     batch_size: int = 100, l2_penalty: float = 0.0,
                     activation: str = "tanh", epochs: int = 2, train_size: int = 5000,
                     seed: int = Query(0, ge=0, le=10_000)):
        problem = check_common(dataset, epochs, train_size)
        cfg = dict(learning_rate=learning_rate, hidden_units=hidden_units,
                   batch_size=batch_size, l2_penalty=l2_penalty, activation=activation)
        if problem is None:
            try:
                runner.space.validate(cfg)
            except InvalidConfig as e:
                problem = f"That configuration is outside the search space: {e}"
        if problem:
            return error_stream(problem)
        job = runner.start(lambda j: runner.train_one(j, dataset, cfg, epochs, train_size, seed))
        return stream(job, request)

    @app.get("/api/race/stream")
    def race_stream(request: Request, dataset: str = "mnist", trials: int = 8,
                    epochs: int = 2, train_size: int = 5000,
                    seed: int = Query(0, ge=0, le=10_000), llm: bool = True,
                    feedback: str = "error", code: str = ""):
        problem = check_common(dataset, epochs, train_size)
        if not 1 <= trials <= settings.max_trials:
            problem = problem or f"Trials must be between 1 and {settings.max_trials}."
        if feedback not in ("error", "flag"):
            problem = problem or "Feedback must be 'error' or 'flag'."
        if llm and not problem:
            if not settings.llm_available:
                problem = ("This server has no Claude API key, so only random search can "
                           "run live. Untick the LLM, or replay a recorded run.")
            elif settings.access_code and not hmac.compare_digest(code, settings.access_code):
                problem = "That access code is not right. Ask the person running the demo."
            elif runner.budget.calls_left() < trials:
                problem = ("Not enough Claude API calls left today for this run. Choose "
                           "fewer trials, or replay a recorded run.")
            elif not runner.budget.take_run(client_ip(request)):
                problem = (f"Each visitor can start {settings.llm_runs_per_ip_hour} live LLM "
                           "runs per hour. Replay a recorded run in the meantime.")
        if problem:
            return error_stream(problem)
        job = runner.start(lambda j: runner.race(j, dataset, trials, epochs, train_size,
                                                 seed, llm, feedback))
        return stream(job, request)

    @app.get("/api/recordings")
    def list_recordings():
        return recordings.listing()

    @app.get("/api/recordings/{rid}")
    def get_recording(rid: str):
        rec = recordings.catalog().get(rid)
        if rec is None:
            raise HTTPException(404, "No such recording.")
        return JSONResponse(rec)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


app = create_app()
