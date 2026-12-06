"""
Shared plotting helpers so all notebooks / report figures look the same.
"""
import matplotlib.pyplot as plt
import numpy as np

from .config import FIGURES_DIR, HYPO_THR, HYPER_THR, SAMPLE_MIN

# Neutral greys for naive baselines, palette slots 1-4 for the real models
MODEL_COLORS = {
    "Persistence": "#8a8984",
    "Linear trend": "#b5b4ae",
    "Linear regression": "#2a78d6",
    "GRU": "#eb6834",
    "TCN": "#1baf7a",
    "Transformer": "#eda100",
}
# Colours of the three input feature sets (CGM only, raw events, IOB / COB)
FEATURE_COLORS = {"cgm": "#2a78d6", "raw_ctx": "#eb6834", "physio_ctx": "#1baf7a"}
# Measured glucose is always near-black, so it never looks like one of the models
TRUE_COLOR = "#0b0b0b"
THRESHOLD_COLOR = "#52514e"


def set_style():
    """Light, recessive axes and grid; thin lines."""
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b5b4ae",
        "axes.grid": True,
        "grid.color": "#e6e5e0",
        "grid.linewidth": 0.6,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "font.size": 10,
    })


def save_figure(fig, name):
    """Save into figures/ as png (for slides) and pdf (for the LaTeX report)."""
    # the same file name is used by the report (pdf, vector) and the slides (png)
    fig.savefig(FIGURES_DIR / f"{name}.png")
    fig.savefig(FIGURES_DIR / f"{name}.pdf")


def plot_thresholds(ax):
    """Dashed hypo / hyper lines with text labels (not colour alone)."""
    ax.axhline(HYPO_THR, color=THRESHOLD_COLOR, ls="--", lw=1)
    ax.axhline(HYPER_THR, color=THRESHOLD_COLOR, ls="--", lw=1)
    # labels sit just right of the plot area, at the height of each line
    xmax = ax.get_xlim()[1]
    ax.text(xmax, HYPO_THR, " hypo 70", va="center", fontsize=8, color=THRESHOLD_COLOR)
    ax.text(xmax, HYPER_THR, " hyper 180", va="center", fontsize=8, color=THRESHOLD_COLOR)


def plot_forecast_example(ax, history, y_true, predictions, probs=None, title=None):
    """
    One prediction example: history, true future and the forecasts.

    :param history: (L,) CGM history in mg/dL (last value = time t)
    :param y_true: (H,) true future CGM
    :param predictions: dict model name -> (H,) forecast
    :param probs: optional dict 'hypo' / 'hyper' -> probability, shown in the title
    """
    # time axis in minutes relative to t: history ends at 0, the forecast starts at +5
    t_hist = (np.arange(len(history)) - len(history) + 1) * SAMPLE_MIN
    t_fut = np.arange(1, len(y_true) + 1) * SAMPLE_MIN

    # history solid, actual future dotted, each model in its fixed colour
    ax.plot(t_hist, history, color=TRUE_COLOR, lw=1.5, label="History")
    ax.plot(t_fut, y_true, color=TRUE_COLOR, lw=1.5, ls=":", label="Actual")
    for name, pred in predictions.items():
        ax.plot(t_fut[: len(pred)], pred, color=MODEL_COLORS.get(name), label=name)
    # vertical line = prediction time t
    ax.axvline(0, color="#b5b4ae", lw=1)
    ax.set_xlabel("minutes relative to prediction time t")
    ax.set_ylabel("glucose (mg/dL)")
    plot_thresholds(ax)

    text = title or ""
    if probs is not None:
        text += f"\nP(hypo)={probs['hypo']:.2f}   P(hyper)={probs['hyper']:.2f}"
    ax.set_title(text.strip())
