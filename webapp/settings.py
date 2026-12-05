"""Web demo settings, read once from environment variables (and .env, if present).

Every limit exists to keep a public deployment cheap and responsive: training runs on a
CPU, and every LLM trial is a paid Claude API call.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    # LLM runs need an API key. Without one the page still works: the playground, random
    # search and the recorded runs need no key.
    llm_available: bool
    # Optional shared code that unlocks live LLM runs (protects the API key on a public URL).
    access_code: str
    max_trials: int
    max_epochs: int
    train_sizes: tuple[int, ...]
    llm_daily_calls: int          # Claude API calls per server per UTC day
    llm_runs_per_ip_hour: int     # live LLM races per visitor IP per hour
    max_concurrent_jobs: int      # training jobs at once; the rest wait in line
    torch_threads: int
    allow_download: bool          # download MNIST at startup if it is missing


def load_settings() -> Settings:
    has_key = bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))
    sizes = tuple(sorted({int(s) for s in os.environ.get(
        "DEMO_TRAIN_SIZES", "2000,5000,10000").split(",") if s.strip().isdigit()}))
    return Settings(
        data_dir=Path(os.environ.get("DEMO_DATA_DIR", ROOT / "data")),
        llm_available=has_key and os.environ.get("DEMO_DISABLE_LLM", "") != "1",
        access_code=os.environ.get("DEMO_ACCESS_CODE", ""),
        max_trials=_int("DEMO_MAX_TRIALS", 10),
        max_epochs=_int("DEMO_MAX_EPOCHS", 5),
        train_sizes=sizes or (5000,),
        llm_daily_calls=_int("DEMO_LLM_DAILY_CALLS", 200),
        llm_runs_per_ip_hour=_int("DEMO_LLM_RUNS_PER_IP_HOUR", 3),
        max_concurrent_jobs=max(1, _int("DEMO_MAX_CONCURRENT_JOBS", 1)),
        torch_threads=max(1, _int("DEMO_TORCH_THREADS", min(4, os.cpu_count() or 1))),
        allow_download=os.environ.get("DEMO_ALLOW_DOWNLOAD", "1") == "1",
    )


# Claude Opus 5.5 list prices (USD per million tokens), for the cost readout only.
PRICE_PER_MTOK = {"claude-opus-5-5": (4.00, 20.00)}
