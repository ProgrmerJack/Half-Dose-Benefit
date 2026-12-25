"""Fig. 4: deaths and serious adverse events on lower against higher doses, deaths against placebo, and median times in cancer.

Reads   results/deaths_and_serious_events.csv, deaths_against_placebo.csv and cancer_times.csv
Writes  figures/output/fig4_deaths_and_serious_events.png and .pdf
"""

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from style import AQUA, BLUE, GREY, GRID, INK, SOFT, save, title
from paths import RESULTS

if __name__ == "__main__":
    D = pd.read_csv(RESULTS / "deaths_and_serious_events.csv")
    fig = plt.figure(figsize=(11.2, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[3.05, 1], wspace=1.05, hspace=0.52)
    axs = [fig.add_subplot(g) for g in gs]
    LAB = {
        "a tenth or less": "A tenth or less",
        "a sixth to a quarter": "A sixth to a quarter",
        "a third": "A third",
        "a half": "Half",
        "0.6 to 0.9": "0.6 to 0.9",
        "all": "All lower doses",
        "up to half a year": "Up to half a year",
        "half a year to a year": "Half a year to a year",
        "over a year": "Over a year",
        "cancer": "Cancer",
        "not cancer": "Other illnesses",
        "5 % or more died": "5% or more died",
    }

    def rows(ax, y, m, lo, hi, c, lab, ticks, lim, events=None, people=None, heads=("events", "people")):
        ax.axvline(1, color=INK, lw=1)
        ax.hlines(y, lo, hi, color=c, lw=1.7, alpha=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels(lab)
        [t.set_color(INK) for t in ax.get_yticklabels()]
        ax.set_xscale("log")
        ax.set_xlim(*lim)
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{v:g}" for v in ticks])
        ax.minorticks_off()
        ax.grid(axis="x", color=GRID, lw=0.7)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        r0 = ax.get_yaxis_transform()
        ax.set_ylim(y[-1] + 0.6, -0.9)
        for q, x, h in ((events, 1.03, heads[0]), (people, 1.2, heads[1])):
            if q is not None:
                ax.text(x, -0.75, h, transform=r0, fontsize=8, color=SOFT)
                [ax.text(x, v, f"{int(e):,}", transform=r0, fontsize=8, color=SOFT, va="center") for v, e in zip(y, q)]

    G = [
        "a tenth or less",
        "a sixth to a quarter",
        "a third",
        "a half",
        "0.6 to 0.9",
        "all",
        "up to half a year",
        "half a year to a year",
        "over a year",
        "cancer",
        "not cancer",
        "5 % or more died",
    ]
    for ax, w, l, t, R, lim, tk in (
        (axs[0], "death", "a", "Deaths", G, (0.72, 1.58), [0.8, 0.9, 1, 1.1, 1.25, 1.5]),
        (axs[1], "serious event", "b", "Serious adverse events", G[:-1], (0.84, 1.08), [0.85, 0.9, 0.95, 1, 1.05]),
    ):
        d = D[D.what == w].drop_duplicates("group").set_index("group").loc[R]
        y = np.arange(len(d)) + np.array([0] * 5 + [0.45] + [0.9] * 3 + [1.35] * (len(d) - 9))
        a = np.array([r == "all" for r in R])
        rows(ax, y, d.ratio, d.lo, d.hi, BLUE, [LAB[r] for r in R], tk, lim, d.events, d.people)
        ax.scatter(d.ratio[~a], y[~a], s=44, color=BLUE, edgecolor="white", linewidth=1.3, zorder=3)
        ax.scatter(d.ratio[a], y[a], s=95, color=BLUE, marker="D", edgecolor="white", linewidth=1.3, zorder=3)
        ax.get_yticklabels()[5].set_fontweight("bold")
        title(ax, l, t, x=-0.62)
        ax.set_xlabel("Risk ratio, lower against higher dose\n(below 1: fewer on the lower dose)")
        for v, h in ((-0.75, "dose"), (y[6] - 0.62, "length of the trial"), (y[9] - 0.62, "illness")):
            ax.text(-0.62, v, h, transform=ax.get_yaxis_transform(), fontsize=8, color=SOFT, va="center")
    P = pd.read_csv(RESULTS / "deaths_against_placebo.csv")
    y = np.array([0, 1, 2.5, 3.5])
    c = [GREY, AQUA] * 2
    rows(
        axs[2],
        y,
        P.ratio,
        P.lo,
        P.hi,
        c,
        ["All trials: highest dose", "lower doses", "Over a year: highest dose", "lower doses"],
        [0.8, 0.9, 1, 1.1],
        (0.78, 1.13),
        P.deaths,
        P.trials,
        ("deaths", "trials"),
    )
    axs[2].scatter(P.ratio, y, s=52, color=c, edgecolor="white", linewidth=1.3, zorder=3)
    title(axs[2], "c", "Deaths against placebo", x=-0.62)
    axs[2].set_xlabel("Risk ratio against placebo in the same trials\n(below 1: fewer than on placebo)")
    K = pd.read_csv(RESULTS / "cancer_times.csv")
    K = K[(K.kind == "all") & K.dose.isin(["half", "all lower doses"])]
    rows(
        axs[3],
        y,
        K.ratio,
        K.lo,
        K.hi,
        AQUA,
        ["No progression: half the dose", "all lower doses", "Survival: half the dose", "all lower doses"],
        [0.8, 0.9, 1],
        (0.76, 1.08),
        K.trials,
        K.people,
        ("trials", "patients"),
    )
    axs[3].scatter(K.ratio, y, s=52, color=AQUA, edgecolor="white", linewidth=1.3, zorder=3)
    title(axs[3], "d", "Cancer: median time", x=-0.62)
    axs[3].set_xlabel("Ratio of the medians, lower against higher dose\n(below 1: shorter on the lower dose)")
    save(fig, "fig4_deaths_and_serious_events")
