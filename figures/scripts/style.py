"""Colours, type and small helpers shared by all figures."""

import pathlib
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import FIGURES
import share_kept

matplotlib.use("Agg")
INK, SOFT, GRID = "#191919", "#5f5f5f", "#e4e4e4"
BLUE, ORANGE, AQUA, GREY, NAVY = "#257de0", "#f47230", "#00b894", "#6d6d6d", "#0b3d7a"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": "#bdbdbd",
        "axes.linewidth": 0.8,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": SOFT,
        "ytick.color": SOFT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
    }
)

STEPS = [(0.075, 0.22), (0.22, 0.29), (0.29, 0.42), (0.42, 0.6), (0.6, 0.8), (1.25, 1.75), (1.75, 2.5), (2.5, 6)]


def averages(P):
    """dose (geometric mean), share kept, interval and number of trials for each step of the dose with 12 trials or more"""
    o = []
    for lo, hi in STEPS:
        d = P[(P.x >= lo) & (P.x < hi)]
        if d.nct.nunique() >= 12:
            o.append((np.exp(np.log(d.x).mean()), *share_kept.share(d)))
    return np.array(o)


def title(ax, l, s, **k):
    """letter and heading of a panel"""
    ax.set_title(f"{l}   {s}", loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=12, **k)


def save(fig, n):
    """the figure as PNG and as PDF without a time stamp, so that a rerun gives the same files"""
    fig.savefig(FIGURES / f"{n}.png", dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(FIGURES / f"{n}.pdf", metadata={"CreationDate": None}, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def hundred(ax, x0, v, steps, label, size=10):
    """100 dots for 100 people, v of them filled: grey up to the first step, blue up to the second, dark blue beyond"""
    X, Y = (q.ravel() for q in np.meshgrid(np.arange(10), np.arange(10)))
    k = np.arange(100)
    on = k < v
    c = np.where(k < steps[0], GREY, np.where(k < min(v, steps[1]), BLUE, NAVY))
    ax.scatter(X[~on] + x0, Y[~on], s=17, color="#e6e6e6", lw=0)
    ax.scatter(X[on] + x0, Y[on], s=17, color=c[on], lw=0)
    ax.text(x0 + 4.5, -3.9, f"{v}", ha="center", va="center", fontsize=17, fontweight="bold")
    ax.text(x0 + 4.5, -1.9, label, ha="center", va="center", fontsize=size, color=SOFT)


def pct(ax, t, axis="y"):
    """ticks in per cent"""
    getattr(ax, f"set_{axis}ticks")(t)
    getattr(ax, f"set_{axis}ticklabels")([f"{100 * v:.0f}%" for v in t])


def forest(ax, lab, m, lo, hi, c, right=None, full=None, mark=0.83):
    """one line per field or medicine: share kept with its interval; open circles where `full` is false; a band at `mark`"""
    y = np.arange(len(m))
    ax.axvline(0.5, color="#bdbdbd", lw=0.9, ls=(0, (4, 3)))
    ax.axvline(mark, color=GRID, lw=5, zorder=0)
    ax.hlines(y, lo, hi, color=c, lw=1.5, alpha=0.55)
    full = np.ones(len(m), bool) if full is None else np.asarray(full)
    m = np.asarray(m)
    ax.scatter(m[full], y[full], s=38, color=c if isinstance(c, str) else np.array(c)[full], edgecolor="white", linewidth=1.2, zorder=3)
    ax.scatter(m[~full], y[~full], s=26, facecolor="white", edgecolor=c, linewidth=1.4, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(lab, color=INK, fontsize=8.5)
    ax.set_ylim(len(m) - 0.3, -0.9)
    ax.set_xlim(0.3, 1.12)
    ax.set_xticks([0.5, 0.75, 1])
    ax.set_xticklabels(["50%", "75%", "100%"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.6)
    if right is not None:
        [ax.text(1.14, i, str(v), fontsize=7.5, color=SOFT, va="center") for i, v in enumerate(right)]
