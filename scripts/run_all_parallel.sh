#!/usr/bin/env bash
# Full experiment grid, one background worker per (dataset, method) pair; each worker runs
# its seeds in order. Runs whose log in results/raw/ already ends with a "final" record are
# skipped, so rerunning this resumes an interrupted grid. Per-worker output goes to
# results/logs/. Threads per worker: THREADS (default: CPU count / number of workers).
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-$( [ -x .venv/bin/python ] && echo .venv/bin/python || echo python )}"

read -ra DATASETS <<< "$("$PY" scripts/config_list.py datasets)"
read -ra METHODS  <<< "$("$PY" scripts/config_list.py methods)"
read -ra SEEDS    <<< "$("$PY" scripts/config_list.py seeds)"
WORKERS=$(( ${#DATASETS[@]} * ${#METHODS[@]} ))
THREADS="${THREADS:-$(( $(nproc) / WORKERS > 0 ? $(nproc) / WORKERS : 1 ))}"
export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
mkdir -p results/logs
echo "datasets: ${DATASETS[*]} | methods: ${METHODS[*]} | seeds: ${SEEDS[*]} | $WORKERS workers x $THREADS threads"

done_run() { [ -s "$1" ] && tail -n 1 "$1" | grep -q '"type": "final"'; }

worker() {
  local d=$1 m=$2
  for s in "${SEEDS[@]}"; do
    if done_run "results/raw/${d}_${m}_seed${s}.jsonl"; then
      echo "=== $d / $m / seed $s: already done, skipping ==="; continue
    fi
    echo "=== $d / $m / seed $s ==="
    "$PY" -m src.run_experiment --dataset "$d" --method "$m" --seed "$s"
  done
}

pids=()
for d in "${DATASETS[@]}"; do
  for m in "${METHODS[@]}"; do
    worker "$d" "$m" > "results/logs/${d}_${m}.log" 2>&1 &
    pids+=($!)
  done
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "grid finished (any worker failed: $fail)"
exit $fail
