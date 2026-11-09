"""Aggregate results/raw/*.jsonl into results/summary/*.csv.

Outputs (TODO):
  trials.csv     - one row per trial (all runs), with best_so_far
  runs.csv       - one row per run: best val acc at trials 5/10/20/30, test acc,
                   % failed, last failing trial index (0 if none)
  by_method.csv  - runs.csv averaged (mean, std) over seeds per dataset x method
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "results" / "raw"
SUMMARY_DIR = ROOT / "results" / "summary"


def main():
    raise NotImplementedError


if __name__ == "__main__":
    main()
