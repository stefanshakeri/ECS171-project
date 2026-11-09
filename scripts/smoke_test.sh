#!/usr/bin/env bash
# Fast sanity check: 3 trials, 1 epoch, every method, both datasets.
set -euo pipefail
cd "$(dirname "$0")/.."

for d in mnist fashion_mnist; do
  for m in random llm_flag llm_error llm_blind; do
    echo "=== smoke: $d / $m ==="
    python -m src.run_experiment --dataset "$d" --method "$m" --seed 0 --trials 3 --epochs 1
  done
done
echo "Smoke test passed."
