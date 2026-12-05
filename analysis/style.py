"""Shared figure style for every analysis figure (static PNGs for the reports).

Palette: the validated categorical palette, light mode, in fixed slot order. Run
through the CVD/contrast validator: slots 1-5 pass on adjacent pairs, slots 1-3 pass
all-pairs. Colors follow the ENTITY (a method or failure type always gets the same
color), never its rank. Three slots fall below 3:1 contrast on the surface, so every
figure carries a legend and/or direct labels, and the numbers also go out as CSV tables.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: scripts and nbconvert
import matplotlib.pyplot as plt  # noqa: E402

# Categorical slots (fixed order; never cycled).
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
CONTEXT_GRAY = "#d6d5cf"   # de-emphasized "all other points" in small multiples

# Sequential (magnitude) colormap: one hue, light -> dark.
SEQ_STEPS = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("seq_blue", ["#fcfcfb", *SEQ_STEPS])

METHOD_ORDER = ["random", "llm_error", "llm_flag", "llm_blind", "bo_tpe"]
METHOD_COLORS = dict(zip(METHOD_ORDER, SLOTS))
METHOD_LABELS = {"random": "Random search", "llm_error": "LLM, error feedback",
                 "llm_flag": "LLM, failed flag", "llm_blind": "LLM, blind",
                 "bo_tpe": "Bayesian opt. (TPE)"}

DATASET_ORDER = ["mnist", "fashion_mnist"]
DATASET_LABELS = {"mnist": "MNIST", "fashion_mnist": "Fashion-MNIST"}

FAILURE_ORDER = ["diverged", "high_loss", "below_chance", "exception", "invalid_proposal"]
FAILURE_COLORS = dict(zip(FAILURE_ORDER, SLOTS))
FAILURE_LABELS = {"diverged": "Diverged (NaN loss)", "high_loss": "Loss above ln 10",
                  "below_chance": "Val acc at chance", "exception": "Runtime error",
                  "invalid_proposal": "Invalid proposal"}

HP_LABELS = {"learning_rate": "Learning rate", "hidden_units": "Hidden units",
             "batch_size": "Batch size", "l2_penalty": "L2 penalty",
             "activation": "Activation"}


def apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Segoe UI", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 10,
        "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 2.0, "lines.markersize": 6,
        "legend.frameon": False, "legend.fontsize": 9,
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    })


def save(fig, out_dir: str | Path, name: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def end_label(ax, x, y, text: str, color: str, dy: float = 0.0) -> None:
    """Direct label at the end of a line: a short colored key + ink-colored text."""
    ax.annotate("— " + text, xy=(x, y), xytext=(6, dy), textcoords="offset points",
                va="center", fontsize=9, color=INK_2, annotation_clip=False)
    ax.plot([x], [y], "o", ms=5, color=color, mec=SURFACE, mew=1.5, zorder=5, clip_on=False)
