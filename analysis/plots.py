"""Result figures (PROJECT_PLAN §10), from run logs, into results/figures/.

    python -m analysis.plots                                   # results/raw -> results/figures
    python -m analysis.plots --logs results/prelim --out results/figures/prelim

Figures:
  efficiency_curves.png   best-so-far val accuracy vs. trial, mean +/- std over seeds
  failure_rates.png       % of trials failed per method, stacked by failure type
  cumulative_failures.png mean cumulative failed trials vs. trial number
  last_failure.png        trial after which each run stops failing (one dot per run)
  hparam_focus.png        every proposed value per hyper-parameter over trials, by method

Every figure has a legend and/or direct labels; the numbers behind them are in
results/summary/ (python -m analysis.aggregate).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from analysis.aggregate import RAW_DIR, load_logs  # noqa: E402
from analysis.style import (DATASET_LABELS, DATASET_ORDER, FAILURE_COLORS,  # noqa: E402
                            FAILURE_LABELS, FAILURE_ORDER, HP_LABELS, INK_2, METHOD_COLORS,
                            METHOD_LABELS, METHOD_ORDER, MUTED, SURFACE, apply_style,
                            end_label, plt, save)

FIG_DIR = ROOT / "results" / "figures"


def _datasets(df):
    return [d for d in DATASET_ORDER if d in set(df["dataset"])]


def _methods(df):
    return [m for m in METHOD_ORDER if m in set(df["method"])]


def _panels(n, width=5.2, height=3.6, rows=1):
    fig, axes = plt.subplots(rows, n, figsize=(width * n, height * rows), squeeze=False,
                             constrained_layout=True)
    return fig, axes


def efficiency_curves(trials: pd.DataFrame, out_dir=FIG_DIR):
    """Main figure: best-so-far validation accuracy vs. trial number."""
    ds = _datasets(trials)
    fig, axes = _panels(len(ds))
    for ax, d in zip(axes[0], ds):
        sub = trials[trials.dataset == d]
        ends = []
        for m in _methods(sub):
            g = sub[sub.method == m].groupby("trial")["best_so_far"]
            mean, std, n = g.mean(), g.std().fillna(0.0), g.count()
            c = METHOD_COLORS[m]
            ax.step(mean.index, mean.values, where="post", color=c,
                    label=f"{METHOD_LABELS[m]} (n={n.max()} seeds)")
            if n.max() > 1:
                ax.fill_between(mean.index, mean - std, mean + std, step="post", color=c,
                                alpha=0.15, lw=0)
            ends.append((mean.index[-1], mean.values[-1], m))
        # Direct labels at the line ends, nudged apart if they would overlap.
        ends.sort(key=lambda e: e[1])
        for i, (x, y, m) in enumerate(ends):
            end_label(ax, x, y, METHOD_LABELS[m], METHOD_COLORS[m], dy=(i - (len(ends) - 1) / 2) * 6)
        succeeded = sub.loc[~sub.failed, "best_so_far"]
        lo = succeeded[succeeded > 0].min() if (succeeded > 0).any() else 0.0
        ax.set_ylim(max(0.0, lo - 0.02), min(1.0, sub.best_so_far.max() + 0.01))
        ax.set_xlim(1, sub.trial.max())
        ax.set_title(DATASET_LABELS.get(d, d))
        ax.set_xlabel("Trial")
        ax.set_ylabel("Best validation accuracy so far")
        ax.legend(loc="lower right")
    return save(fig, out_dir, "efficiency_curves")


def failure_rates(runs: pd.DataFrame, out_dir=FIG_DIR):
    """% of trials failed per method (mean over seeds), stacked by failure type."""
    ds = _datasets(runs)
    fig, axes = _panels(len(ds), width=4.6)
    used = [ft for ft in FAILURE_ORDER if runs.get(f"fail_{ft}", pd.Series([0])).sum() > 0]
    for ax, d in zip(axes[0], ds):
        sub = runs[runs.dataset == d]
        methods = _methods(sub)
        x = np.arange(len(methods))
        bottom = np.zeros(len(methods))
        for ft in used:
            pct = np.array([(100 * sub[sub.method == m][f"fail_{ft}"] / sub[sub.method == m].n_trials).mean()
                            for m in methods])
            ax.bar(x, pct, bottom=bottom, width=0.55, color=FAILURE_COLORS[ft],
                   edgecolor=SURFACE, linewidth=2, label=FAILURE_LABELS[ft])
            bottom += pct
        for xi, total in zip(x, bottom):
            ax.annotate(f"{total:.1f}%", (xi, total), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=9, color=INK_2)
        ax.set_xticks(x, [METHOD_LABELS[m] for m in methods])
        ax.set_ylim(0, max(5.0, bottom.max() * 1.25))
        ax.grid(axis="x", visible=False)
        ax.set_title(DATASET_LABELS.get(d, d))
        ax.set_ylabel("Trials failed (%, mean over seeds)")
    if used:
        axes[0][-1].legend(loc="upper right", title="Failure type", title_fontsize=9)
    return save(fig, out_dir, "failure_rates")


def cumulative_failures(trials: pd.DataFrame, out_dir=FIG_DIR):
    ds = _datasets(trials)
    fig, axes = _panels(len(ds))
    for ax, d in zip(axes[0], ds):
        sub = trials[trials.dataset == d].sort_values("trial")
        for m in _methods(sub):
            s = sub[sub.method == m].copy()
            s["cum"] = s.groupby("run_id")["failed"].cumsum()
            mean = s.groupby("trial")["cum"].mean()
            ax.step(mean.index, mean.values, where="post", color=METHOD_COLORS[m],
                    label=METHOD_LABELS[m])
        ax.set_xlim(1, sub.trial.max())
        ax.set_ylim(bottom=0)
        ax.set_title(DATASET_LABELS.get(d, d))
        ax.set_xlabel("Trial")
        ax.set_ylabel("Failed trials so far (mean over seeds)")
        ax.legend(loc="upper left")
    return save(fig, out_dir, "cumulative_failures")


def last_failure(runs: pd.DataFrame, out_dir=FIG_DIR):
    """One dot per run: the trial after which it never fails again (0 = never failed)."""
    ds = _datasets(runs)
    fig, axes = _panels(len(ds), width=4.2)
    rng = np.random.default_rng(0)
    for ax, d in zip(axes[0], ds):
        sub = runs[runs.dataset == d]
        methods = _methods(sub)
        for i, m in enumerate(methods):
            y = sub[sub.method == m]["last_failed_trial"].to_numpy(dtype=float)
            jitter = rng.uniform(-0.12, 0.12, len(y))
            ax.scatter(i + jitter, y, s=64, color=METHOD_COLORS[m], edgecolor=SURFACE,
                       linewidth=2, zorder=3, label=METHOD_LABELS[m])
            if len(y):
                med = np.median(y)
                ax.plot([i - 0.25, i + 0.25], [med, med], color=INK_2, lw=1.5, zorder=4)
                ax.annotate(f"median {med:g}", (i + 0.27, med), va="center", fontsize=8,
                            color=INK_2)
        ax.set_xticks(range(len(methods)), [METHOD_LABELS[m] for m in methods])
        ax.set_xlim(-0.6, len(methods) - 0.1)
        ax.set_ylim(-1, max(5, sub.n_trials.max()) + 1)
        ax.grid(axis="x", visible=False)
        ax.set_title(DATASET_LABELS.get(d, d))
        ax.set_ylabel("Last failing trial (0 = none)")
    return save(fig, out_dir, "last_failure")


def hparam_focus(trials: pd.DataFrame, out_dir=FIG_DIR):
    """Every proposed value, per hyper-parameter (rows) and dataset (columns), by method.
    Hollow markers = failed trials, so failure is not encoded by color alone."""
    ds = _datasets(trials)
    hps = ["learning_rate", "hidden_units", "batch_size", "l2_penalty", "activation"]
    fig, axes = plt.subplots(len(hps), len(ds), figsize=(5.4 * len(ds), 2.1 * len(hps)),
                             squeeze=False, sharex=True, constrained_layout=True)
    for j, d in enumerate(ds):
        sub = trials[trials.dataset == d]
        methods = _methods(sub)
        offsets = {m: (k - (len(methods) - 1) / 2) * 0.18 for k, m in enumerate(methods)}
        for i, hp in enumerate(hps):
            ax = axes[i][j]
            for m in methods:
                s = sub[(sub.method == m) & sub[hp].notna()]
                x = s.trial + offsets[m]
                if hp == "activation":
                    y = s[hp].map({"sigmoid": 0, "tanh": 1, "relu": 2})
                else:
                    y = pd.to_numeric(s[hp], errors="coerce")
                ok, bad = ~s.failed, s.failed
                c = METHOD_COLORS[m]
                ax.scatter(x[ok], y[ok], s=26, color=c, alpha=0.8, lw=0,
                           label=METHOD_LABELS[m] if i == 0 else None)
                ax.scatter(x[bad], y[bad], s=30, facecolor="none", edgecolor=c, lw=1.4,
                           label=(f"{METHOD_LABELS[m]}, failed" if i == 0 and bad.any() else None))
            if hp in ("learning_rate", "hidden_units"):
                ax.set_yscale("log")
            elif hp == "l2_penalty":
                ax.set_yscale("symlog", linthresh=1e-7)
                ax.set_ylim(bottom=-1e-8)
            elif hp == "batch_size":
                vals = sorted(pd.to_numeric(sub[hp], errors="coerce").dropna().unique())
                ax.set_yticks(vals)
                ax.set_ylim(min(vals, default=0) - 15, max(vals, default=100) + 15)
            elif hp == "activation":
                ax.set_yticks([0, 1], ["sigmoid", "tanh"])
                ax.set_ylim(-0.5, 1.5)
            if j == 0:
                ax.set_ylabel(HP_LABELS[hp])
            if i == 0:
                ax.set_title(DATASET_LABELS.get(d, d))
        axes[-1][j].set_xlabel("Trial")
    axes[0][-1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    return save(fig, out_dir, "hparam_focus")


def make_all(logs_dir=RAW_DIR, out_dir=FIG_DIR) -> list[Path]:
    apply_style()
    trials, runs = load_logs(logs_dir)
    if runs.empty:
        print(f"No complete runs in {logs_dir}; nothing to plot.")
        return []
    paths = [efficiency_curves(trials, out_dir), failure_rates(runs, out_dir),
             cumulative_failures(trials, out_dir), last_failure(runs, out_dir),
             hparam_focus(trials, out_dir)]
    for p in paths:
        print(f"wrote {p}")
    return paths


def main(argv=None):
    ap = argparse.ArgumentParser(description="Make result figures from run logs.")
    ap.add_argument("--logs", default=str(RAW_DIR))
    ap.add_argument("--out", default=str(FIG_DIR))
    args = ap.parse_args(argv)
    make_all(args.logs, args.out)


if __name__ == "__main__":
    main()
