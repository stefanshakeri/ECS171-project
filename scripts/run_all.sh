#!/usr/bin/env bash
# Full experiment grid: every dataset x method x seed (see configs/experiment.yaml).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python )}"

DATASETS=(mnist fashion_mnist)
METHODS=(random llm_flag llm_error llm_blind)
SEEDS=(0 1 2 3 4)

for d in "${DATASETS[@]}"; do
  for m in "${METHODS[@]}"; do
    for s in "${SEEDS[@]}"; do
      echo "=== $d / $m / seed $s ==="
      "$PY" -m src.run_experiment --dataset "$d" --method "$m" --seed "$s"
    done
  done
done
