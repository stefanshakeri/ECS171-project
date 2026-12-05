"""Runs demo jobs in background threads and turns them into a stream of events.

A job is either one training run (the playground) or a race between random search and
the LLM. Each job runs in its own thread and puts plain-dict events on a queue; the web
layer forwards them to the browser as server-sent events. The objective is the real one
from src/train.py, so the demo shows exactly what the experiment measures, only with less
data and fewer epochs.
"""
from __future__ import annotations

import math
import queue
import threading
import time
from collections import OrderedDict, defaultdict, deque
from datetime import datetime, timezone
from typing import Any, Callable

import torch

from src.data import load_splits
from src.optimizers.random_search import RandomSearch
from src.run_experiment import seed_everything, summarize_run
from src.search_space import InvalidConfig, SearchSpace
from src.train import (FAILURE_MAX_TRAIN_LOSS, FAILURE_VAL_ACC_THRESHOLD, TrialCancelled,
                       evaluate_proposal, evaluate_test, invalid_proposal_result,
                       train_and_evaluate)
from src.trial import Trial

from .settings import PRICE_PER_MTOK, Settings

DATASETS = ("mnist", "fashion_mnist")
END_EVENTS = {"done", "fatal", "cancelled"}


def clean(obj: Any) -> Any:
    """Strict-JSON-safe copy: non-finite floats become None."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    return obj


def llm_cost(model: str, input_tokens: int, output_tokens: int) -> float | None:
    price = PRICE_PER_MTOK.get(model)
    if not price:
        return None
    return (input_tokens * price[0] + output_tokens * price[1]) / 1e6


# --------------------------------------------------------------------------- data


class DataCache:
    """Keeps the most recently used (dataset, train size) splits in memory."""

    def __init__(self, settings: Settings, capacity: int = 2):
        self.settings = settings
        self.capacity = capacity
        self._items: OrderedDict[tuple[str, int], Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, dataset: str, train_size: int):
        key = (dataset, train_size)
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                return self._items[key]
            splits = load_splits(dataset, root=self.settings.data_dir, split_seed=0,
                                 val_size=10_000, train_subsample=train_size,
                                 download=self.settings.allow_download)
            self._items[key] = splits
            while len(self._items) > self.capacity:
                self._items.popitem(last=False)
            return splits


# --------------------------------------------------------------------------- limits


class Budget:
    """Daily cap on Claude API calls, plus a per-visitor cap on live LLM races.
    In memory: a restart resets both, which is acceptable for a classroom demo."""

    def __init__(self, daily_calls: int, runs_per_ip_hour: int):
        self.daily_calls = daily_calls
        self.runs_per_ip_hour = runs_per_ip_hour
        self._day = ""
        self._calls = 0
        self._runs: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()

    def _roll(self):
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        if today != self._day:
            self._day, self._calls = today, 0

    def calls_left(self) -> int:
        with self._lock:
            self._roll()
            return max(0, self.daily_calls - self._calls)

    def take_call(self) -> bool:
        with self._lock:
            self._roll()
            if self._calls >= self.daily_calls:
                return False
            self._calls += 1
            return True

    def take_run(self, ip: str) -> bool:
        now = time.time()
        with self._lock:
            runs = self._runs[ip]
            while runs and now - runs[0] > 3600:
                runs.popleft()
            if len(runs) >= self.runs_per_ip_hour:
                return False
            runs.append(now)
            return True


# --------------------------------------------------------------------------- jobs


class Job:
    def __init__(self):
        self.events: queue.Queue = queue.Queue()
        self.cancelled = threading.Event()

    def emit(self, type_: str, **data: Any) -> None:
        self.events.put(clean({"type": type_, **data}))

    def next_event(self, timeout: float) -> dict | None:
        try:
            return self.events.get(timeout=timeout)
        except queue.Empty:
            return None

    def check(self) -> None:
        if self.cancelled.is_set():
            raise TrialCancelled()


class Runner:
    """Starts jobs, at most `max_concurrent_jobs` training at once."""

    def __init__(self, settings: Settings, space: SearchSpace | None = None,
                 data: DataCache | None = None, llm_factory: Callable | None = None,
                 llm_cfg: dict | None = None):
        self.settings = settings
        self.space = space or SearchSpace.load()
        self.data = data or DataCache(settings)
        self.slots = threading.Semaphore(settings.max_concurrent_jobs)
        self.budget = Budget(settings.llm_daily_calls, settings.llm_runs_per_ip_hour)
        self.llm_cfg = llm_cfg or {}
        self.llm_factory = llm_factory
        self._waiting = 0
        self._wlock = threading.Lock()
        torch.set_num_threads(settings.torch_threads)

    # ----------------------------------------------------------------- plumbing

    def start(self, target: Callable[[Job], None]) -> Job:
        job = Job()
        threading.Thread(target=self._run, args=(job, target), daemon=True).start()
        return job

    def _run(self, job: Job, target: Callable[[Job], None]) -> None:
        if not self.slots.acquire(blocking=False):
            with self._wlock:
                self._waiting += 1
                ahead = self._waiting
            job.emit("queued", position=ahead,
                     message="Another visitor's run is training. Yours starts next.")
            while not self.slots.acquire(timeout=1.0):
                if job.cancelled.is_set():
                    with self._wlock:
                        self._waiting -= 1
                    return
            with self._wlock:
                self._waiting -= 1
        try:
            target(job)
        except TrialCancelled:
            job.emit("cancelled")
        except Exception as e:  # noqa: BLE001: report anything unexpected to the page
            job.emit("fatal", message=f"{type(e).__name__}: {e}")
        finally:
            self.slots.release()

    def _progress(self, job: Job, lane: str, trial: int):
        def cb(epoch: int, batch: int, n_batches: int, loss: float) -> None:
            job.check()
            job.emit("progress", lane=lane, trial=trial, epoch=epoch, batch=batch,
                     n_batches=n_batches, x=(epoch - 1) + batch / n_batches, loss=loss)
        return cb

    def _make_llm(self, dataset: str, seed: int, trials: int, feedback: str):
        if self.llm_factory is not None:
            return self.llm_factory(space=self.space, seed=seed, dataset=dataset,
                                    total_trials=trials, mode=feedback)
        from .demo_llm import DemoLLMOptimizer
        return DemoLLMOptimizer(self.space, seed=seed, mode=feedback, dataset=dataset,
                                total_trials=trials, **self.llm_cfg)

    # ----------------------------------------------------------------- playground

    def train_one(self, job: Job, dataset: str, config: dict, epochs: int,
                  train_size: int, seed: int) -> None:
        job.emit("status", message=f"Loading {dataset} ({train_size:,} training images)...")
        splits = self.data.get(dataset, train_size)
        config = self.space.validate(config)
        seed_everything(seed)
        job.emit("start", config=config, epochs=epochs, train_size=train_size,
                 val_size=len(splits.val))
        result = train_and_evaluate(
            config, splits.train, splits.val, epochs, seed,
            failure_threshold=FAILURE_VAL_ACC_THRESHOLD,
            weight_init=self.space.fixed.get("weight_init", "glorot_uniform"),
            max_train_loss=FAILURE_MAX_TRAIN_LOSS,
            progress=self._progress(job, "play", 1))
        job.emit("done", config=config, **result.to_dict())

    # ----------------------------------------------------------------- race

    def race(self, job: Job, dataset: str, trials: int, epochs: int, train_size: int,
             seed: int, use_llm: bool, feedback: str) -> None:
        job.emit("status", message=f"Loading {dataset} ({train_size:,} training images)...")
        splits = self.data.get(dataset, train_size)
        seed_everything(seed)
        lanes: dict[str, Any] = {"random": RandomSearch(self.space, seed=seed)}
        if use_llm:
            lanes["llm"] = self._make_llm(dataset, seed, trials, feedback)
        history: dict[str, list[Trial]] = {lane: [] for lane in lanes}
        tokens = {lane: {"input": 0, "output": 0, "cost": 0.0} for lane in lanes}
        job.emit("start", lanes=list(lanes), trials=trials, epochs=epochs,
                 train_size=train_size, val_size=len(splits.val), seed=seed,
                 feedback=feedback if use_llm else None,
                 model=getattr(lanes.get("llm"), "model", None))

        for t in range(1, trials + 1):
            for lane in list(lanes):
                job.check()
                opt = lanes[lane]
                job.emit("trial_start", lane=lane, trial=t)
                if lane == "llm":
                    raw = self._llm_propose(job, opt, history[lane], t, tokens[lane])
                    if raw is _STOP_LANE:
                        del lanes[lane]
                        continue
                else:
                    raw = opt.propose(history[lane])
                    job.emit("proposal", lane=lane, trial=t, config=raw,
                             source="random sample")
                if isinstance(raw, InvalidConfig):
                    config, result = {}, invalid_proposal_result(raw)
                else:
                    config, result = evaluate_proposal(
                        raw, self.space, splits.train, splits.val, epochs, seed,
                        FAILURE_VAL_ACC_THRESHOLD, FAILURE_MAX_TRAIN_LOSS,
                        progress=self._progress(job, lane, t))
                history[lane].append(Trial(t, config, result))
                best = summarize_run([h.result for h in history[lane]], [])["best_so_far"][-1]
                job.emit("trial_end", lane=lane, trial=t, config=config,
                         best_so_far=best, **result.to_dict())

        summary = {}
        for lane, hist in history.items():
            s = summarize_run([h.result for h in hist], [])
            test_acc = None
            if s["best_trial"] is not None:
                job.check()
                job.emit("status", message=f"Scoring the best {_LANE_NAMES[lane]} "
                                           "configuration on the test set...")
                test_acc = evaluate_test(hist[s["best_trial"] - 1].config, splits.train,
                                         splits.test, epochs, seed)
            summary[lane] = {k: s[k] for k in ("best_trial", "best_val_acc", "n_failed",
                                               "last_failed_trial", "failures_by_type")}
            summary[lane].update(test_acc=test_acc, n_trials=len(hist),
                                 best_config=(hist[s["best_trial"] - 1].config
                                              if s["best_trial"] else None),
                                 **({"tokens": tokens[lane]} if lane == "llm" else {}))
        job.emit("done", summary=summary)

    def _llm_propose(self, job: Job, opt, hist: list[Trial], t: int, tok: dict):
        """Ask Claude for the next config. Returns the raw proposal, an InvalidConfig
        (counts as a failed trial), or _STOP_LANE when the LLM cannot continue."""
        prompt = opt.render_prompt(hist)
        job.emit("llm_prompt", lane="llm", trial=t, prompt=prompt, system=opt.system_prompt)
        if not self.budget.take_call():
            job.emit("lane_stopped", lane="llm", message=(
                "The demo's daily limit of Claude API calls is used up, so the LLM stops "
                "here. Random search continues. Try again tomorrow or replay a recorded run."))
            return _STOP_LANE
        started = time.perf_counter()
        try:
            raw = opt.propose(hist)
        except InvalidConfig as e:
            raw = e
        except Exception as e:  # noqa: BLE001: auth/network errors stop the LLM lane only
            job.emit("lane_stopped", lane="llm",
                     message=f"The Claude API call failed ({type(e).__name__}: {e}). "
                             "The LLM stops here; random search continues.")
            return _STOP_LANE
        call = dict(opt.last_call or {})
        inp, out = call.get("input_tokens") or 0, call.get("output_tokens") or 0
        cost = llm_cost(call.get("llm_model") or opt.model, inp, out)
        tok["input"] += inp
        tok["output"] += out
        tok["cost"] += cost or 0.0
        job.emit("llm_reply", lane="llm", trial=t, response=call.get("response"),
                 rationale=call.get("rationale"), thinking=call.get("thinking"),
                 served_model=call.get("served_model"), stop_reason=call.get("stop_reason"),
                 input_tokens=inp, output_tokens=out, cost=cost,
                 seconds=time.perf_counter() - started,
                 invalid=str(raw) if isinstance(raw, InvalidConfig) else None)
        if not isinstance(raw, InvalidConfig):
            job.emit("proposal", lane="llm", trial=t, config=raw, source="Claude")
        return raw


_STOP_LANE = object()
_LANE_NAMES = {"random": "random-search", "llm": "LLM"}
