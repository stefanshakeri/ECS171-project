"""Estimate the LLM cost of the full experiment grid from token usage that is already
logged (PROJECT_PLAN §7). Run the smoke test first, then:

    python scripts/estimate_llm_cost.py [--input-price 4.0 --output-price 20.0]

Prices are USD per 1M tokens (defaults: claude-opus-5-5 list price; check the current
pricing page). Input tokens grow with the history, so they are fitted linearly against the
trial number and summed over trials 1..N. Output tokens (including thinking) are averaged.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-price", type=float, default=4.0)
    ap.add_argument("--output-price", type=float, default=20.0)
    ap.add_argument("--config", default=str(ROOT / "configs" / "experiment.yaml"))
    ap.add_argument("--logs", default=str(ROOT / "results" / "smoke"),
                    help="directory of JSONL logs to read (default: results/smoke)")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))

    rows = []
    for path in sorted(Path(args.logs).glob("*.jsonl")):
        for line in open(path):
            r = json.loads(line)
            if r.get("type") == "trial" and r.get("input_tokens") is not None:
                rows.append((r["trial"], r["input_tokens"], r["output_tokens"]))
    if not rows:
        sys.exit(f"No LLM token usage in {args.logs}. Run scripts/smoke_test.sh first.")

    t, inp, out = (np.array(c, dtype=float) for c in zip(*rows))
    slope, intercept = np.polyfit(t, inp, 1) if len(set(t)) > 1 else (0.0, inp.mean())
    n = cfg["trials_per_run"]
    trials = np.arange(1, n + 1)
    in_per_run = float(np.clip(intercept + slope * trials, 0, None).sum())
    out_per_run = float(out.mean()) * n

    llm_methods = [m for m in cfg["methods"] if m.startswith("llm_")]
    runs = len(llm_methods) * len(cfg["datasets"]) * len(cfg["seeds"])
    cost_run = (in_per_run * args.input_price + out_per_run * args.output_price) / 1e6

    print(f"observed LLM calls:      {len(rows)}")
    print(f"input tokens / call:     {intercept:.0f} + {slope:.1f} x trial")
    print(f"output tokens / call:    {out.mean():.0f} (mean, includes thinking)")
    print(f"per run ({n} trials):     {in_per_run:,.0f} in, {out_per_run:,.0f} out -> ${cost_run:.2f}")
    print(f"full grid ({runs} LLM runs): ${cost_run * runs:,.2f}")


if __name__ == "__main__":
    main()
