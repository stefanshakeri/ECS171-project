# LLMs for Hyper-Parameter Optimization

ECS 171 project: Stefan Shakeri, Shota Ruo, Shu-Hua Chen.

Compares random search (Bergstra & Bengio, 2012) with an LLM-based sequential proposer
for tuning a one-hidden-layer MLP on MNIST and Fashion-MNIST.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env               # then add your LLM API key
python scripts/download_data.py    # caches MNIST + Fashion-MNIST in data/
```

## Running

```bash
# One run
python -m src.run_experiment --method random --dataset mnist --seed 0 --trials 30

# Quick sanity check (3 trials, 1 epoch, configured methods, both datasets)
bash scripts/smoke_test.sh

# Full experiment grid
bash scripts/run_all.sh
```

Methods run by default: `random`, `llm_error` (set in `configs/experiment.yaml`; `llm_flag`
and `llm_blind` are implemented but disabled to save API credits). Datasets: `mnist`, `fashion_mnist`.

## Layout

| Path | Contents |
|---|---|
| `configs/` | Search space and experiment settings |
| `src/` | Data, model, training, optimizers, prompts, experiment runner |
| `scripts/` | Data download and batch-run scripts |
| `results/raw/` | One JSONL log per run (git-ignored) |
| `results/summary/`, `results/figures/` | Aggregated CSVs and figures |
| `analysis/` | EDA, aggregation, plotting |
| `tests/` | Unit tests (`pytest`) |
| `report/` | Mid-quarter report, final report, slides |
