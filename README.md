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

## Analysis

```bash
python -m analysis.aggregate    # results/raw/*.jsonl -> results/summary/ (CSVs + accuracy_table.md)
python -m analysis.plots        # -> results/figures/ (efficiency, failures, hyper-parameter focus)

# Notebooks (or open them and Run All). EDA uses the downloaded data plus the free
# preliminary random-search runs in results/prelim/.
jupyter nbconvert --to notebook --execute --inplace analysis/eda.ipynb
jupyter nbconvert --to notebook --execute --inplace analysis/exploration.ipynb
```

Preliminary runs for the mid-quarter report (random search only, no API cost):

```bash
for d in mnist fashion_mnist; do
  python -m src.run_experiment --method random --dataset $d --seed 0 --trials 30 \
    --epochs 3 --train-subsample 10000 --out-dir results/prelim
done
```

## Interactive web demo

`webapp/` is a website that shows the project interactively. Visitors can:

- read what each of the five hyper-parameters does;
- train one network themselves and watch the loss curve live;
- race random search against Claude, trial by trial. The page shows the exact prompt Claude receives, its JSON reply, a one-sentence rationale, the best-so-far curve and a map of where each method searched;
- replay recorded runs (the smoke test and the preliminary random search, plus the full experiment once `results/raw/` has runs). Replays need no API key and cost nothing.

Training uses the real objective from `src/train.py`, with fewer images and epochs so that a trial takes about a second on a CPU.

### Hosted version (no server)

`webapp/artifact/` is the same site running entirely in the browser, published as a claude.ai Artifact. The MLP trains in a Web Worker (`worker.js`, a reimplementation of `src/train.py`), and Claude is called through the page on each visitor's own Claude account, so it uses no API key. Rebuild its data files with `python scripts/build_web_artifact.py`.

To run that same page on your own machine instead of claude.ai:

```bash
.venv/bin/uvicorn webapp.local_artifact:app --port 8001   # then open http://localhost:8001
```

The files in `webapp/artifact/` are served unchanged. `webapp/local_claude.js` gives the page the `claude.use("sample")` function it gets on claude.ai. Here that function calls the Claude API with `ANTHROPIC_API_KEY` from `.env`, using the same model and effort. Every live race therefore spends your API credit, at about $0.01–0.02 per Claude trial. Without a key, Claude is switched off and random search and replays still work. Keep the server on localhost (uvicorn's default): anyone who can reach `/api/sample` spends your credit.

### Run it locally

```bash
pip install -r requirements.txt          # includes fastapi and uvicorn
python scripts/download_data.py          # once
uvicorn webapp.app:app --port 8000       # then open http://localhost:8000
```

Live Claude runs are turned on only when `ANTHROPIC_API_KEY` is set (in `.env` or the environment). Without a key, the playground, random-search races and replays all still work.

### Deploy it

The `Dockerfile` builds a self-contained image: CPU-only PyTorch, with both datasets downloaded at build time. It runs on any host that runs containers, such as Render, Fly.io, Railway, Google Cloud Run or a Hugging Face Docker Space.

```bash
docker build -t hpo-demo .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY=sk-ant-... -e DEMO_ACCESS_CODE=ecs171 hpo-demo
```

Set the API key as a secret in the host's dashboard. Never put it in the image: `.dockerignore` excludes `.env`. The server listens on `$PORT` (default 8000); on a Hugging Face Space, set `app_port: 8000` in the Space's README. Give it at least 1 GB of RAM and 1 CPU.

These environment variables limit cost and load:

| Variable | Default | Meaning |
|---|---|---|
| `DEMO_ACCESS_CODE` | (none) | If set, visitors must enter this code to start a live Claude run. Recommended for a public URL. |
| `DEMO_LLM_DAILY_CALLS` | 200 | Claude API calls per UTC day, server-wide. At about $0.01–0.02 per call, that caps spending near $4 a day. |
| `DEMO_LLM_RUNS_PER_IP_HOUR` | 3 | Live Claude races per visitor per hour |
| `DEMO_MAX_TRIALS` / `DEMO_MAX_EPOCHS` | 10 / 5 | Largest race and longest training a visitor can choose |
| `DEMO_TRAIN_SIZES` | 2000,5000,10000 | Training-set sizes offered |
| `DEMO_MAX_CONCURRENT_JOBS` | 1 | Trainings at once; later requests wait in line |
| `DEMO_DISABLE_LLM` | (unset) | `1` turns live Claude runs off even when a key is set |

The limits are kept in memory, so a restart resets them. The per-visitor limit reads `X-Forwarded-For`, which a determined visitor can fake; the daily call cap is the hard limit on spending.

**How the demo differs from the experiment.** In the demo, Claude adds a short rationale to each proposal, and its thinking summary is shown when it has one. The experiment asks for the configuration only. `webapp/demo_llm.py` subclasses the experiment's optimizer and changes nothing else.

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
| `webapp/` | Interactive web demo (FastAPI backend, static page, recorded runs) |
