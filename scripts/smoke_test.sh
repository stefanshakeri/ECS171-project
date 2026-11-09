#!/usr/bin/env bash
# Fast sanity check: 3 trials, 1 epoch, both datasets. Logs go to results/smoke/
# (not results/raw/) so they never mix with real runs.
#
#   bash scripts/smoke_test.sh                 # all methods (LLM methods need an API key)
#   bash scripts/smoke_test.sh random          # only the methods you list
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python )}"

METHODS=("$@")
[ ${#METHODS[@]} -eq 0 ] && METHODS=(random llm_flag llm_error llm_blind)

for d in mnist fashion_mnist; do
  for m in "${METHODS[@]}"; do
    echo "=== smoke: $d / $m ==="
    "$PY" -m src.run_experiment --dataset "$d" --method "$m" --seed 0 --trials 3 --epochs 1 \
      --out-dir results/smoke
  done
done
echo "Smoke test passed. Logs in results/smoke/"
