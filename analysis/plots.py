"""Figures from results/summary/ into results/figures/ (PROJECT_PLAN §10).

TODO:
  1. efficiency_curves   - best-so-far val acc vs. trial, mean +/- std, per dataset
  2. failure_rates       - % failed per method + cumulative failures vs. trial
  3. last_failure        - distribution of last failing trial index per method
  4. hparam_focus        - proposed values over trials per hyper-parameter, LLM vs. random
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_DIR = ROOT / "results" / "summary"
FIG_DIR = ROOT / "results" / "figures"


def main():
    raise NotImplementedError


if __name__ == "__main__":
    main()
