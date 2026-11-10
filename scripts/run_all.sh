#!/usr/bin/env bash
# Full experiment grid: every dataset x method x seed listed in configs/experiment.yaml.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python )}"

read -ra DATASETS <<< "$("$PY" scripts/config_list.py datasets)"
read -ra METHODS  <<< "$("$PY" scripts/config_list.py methods)"
read -ra SEEDS    <<< "$("$PY" scripts/config_list.py seeds)"
echo "datasets: ${DATASETS[*]} | methods: ${METHODS[*]} | seeds: ${SEEDS[*]}"

for d in "${DATASETS[@]}"; do
  for m in "${METHODS[@]}"; do
    for s in "${SEEDS[@]}"; do
      echo "=== $d / $m / seed $s ==="
      "$PY" -m src.run_experiment --dataset "$d" --method "$m" --seed "$s"
    done
  done
done
