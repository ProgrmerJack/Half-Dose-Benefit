"""Fig. 6: the curves of all medicines, what the same amount of medicine achieves when it is shared, and the doses people take.

Reads   data/derived/approved_dose.pkl and approved_dose_side_effects.pkl; results/curve_of_all_medicines.txt and doses_people_take.csv
Writes  figures/output/fig6_curves_supply_and_use.png and .pdf
"""

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from style import AQUA, BLUE, GREY, GRID, INK, ORANGE, SOFT, averages, pct, save, title
from paths import DERIVED, RESULTS
import dose_curves

if __name__ == "__main__":
    B = pd.read_pickle(DERIVED / "approved_dose.pkl")
    B = B[B.zt.abs() > 3.3]
    S = pd.read_pickle(DERIVED / "approved_dose_side_effects.pkl")
    qb, qs = averages(B), averages(S)
    u = np.log(dose_curves.GRID)
    p = np.loadtxt(RESULTS / "curve_of_all_medicines.txt")
    w = np.exp(-0.5 * ((u - p[0]) / np.exp(p[1])) ** 2)
    w /= w.sum()
    x = np.exp(np.linspace(np.log(0.05), np.log(4), 120))
    Y = np.array([[dose_curves.saturation(a, k) for k in dose_curves.GRID] for a in x])
    q = lambda y, f: y[np.argsort(y)][np.searchsorted(np.cumsum(w[np.argsort(y)]), f)]
    b = {f: np.array([q(y, f) for y in Y]) for f in (0.1, 0.25, 0.5, 0.75, 0.9)}
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(14.6, 4.6), gridspec_kw=dict(width_ratios=[1.12, 1.08, 0.78], wspace=0.38))
    ax.fill_between(x, b[0.1], b[0.9], color=BLUE, alpha=0.13, lw=0)
    ax.fill_between(x, b[0.25], b[0.75], color=BLUE, alpha=0.22, lw=0)
    ax.plot(x, b[0.5], color=BLUE, lw=2)
    ax.scatter(qb[:, 0], qb[:, 1], s=46, color=INK, edgecolor="white", linewidth=1.3, zorder=5)
    ax.vlines(qb[:, 0], qb[:, 2], qb[:, 3], color=INK, lw=1.2, alpha=0.6, zorder=4)
    ax.axvline(1, color="#9a9a9a", lw=0.9, ls=(0, (4, 3)))
    ax.text(1.05, 0.07, "highest\napproved dose", fontsize=8.5, color=SOFT, va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.0625, 0.125, 0.25, 0.5, 1, 2, 4])
    ax.set_xticklabels(["1/16", "1/8", "1/4", "1/2", "1", "2", "4"])
    ax.minorticks_off()
    ax.set_xlim(0.05, 4)
    ax.set_ylim(0, 1.7)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1, 1.25, 1.5])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%", "125%", "150%"])
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_xlabel("Dose, relative to the highest approved dose")
    ax.set_ylabel("Share of the effect at the approved dose")
    title(ax, "a", "Every medicine has its own curve")
    for yy, h, t in (
        (1.62, "l", "median medicine"),
        (1.52, "b", "middle half and middle 80% of medicines"),
        (1.42, "p", "average measured in the trials"),
    ):
        if h == "l":
            ax.plot([0.055, 0.07], [yy, yy], color=BLUE, lw=2)
        elif h == "b":
            ax.fill_between([0.055, 0.07], yy - 0.03, yy + 0.03, color=BLUE, alpha=0.13, lw=0)
            ax.fill_between([0.055, 0.07], yy - 0.03, yy + 0.03, color=BLUE, alpha=0.12, lw=0)
        else:
            ax.scatter([0.0622], [yy], s=40, color=INK, edgecolor="white", linewidth=1.2)
        ax.text(0.075, yy, t, va="center", fontsize=8.5)
    g = lambda q, v: q[np.argmin(np.abs(np.log(q[:, 0] / v)))]
    n = [1, 1.5, 2, 3, 4]
    lab = ["1", "1.5", "2", "3", "4"]
    Z = []
    for k, (Q, c, s) in enumerate(((qb, BLUE, "Benefit"), (qs, ORANGE, "Side effects"))):
        v = np.array([(1, 1, 1)] + [tuple(g(Q, 1 / a)[1:4] * a) for a in n[1:]])
        X = np.arange(5) + (k - 0.5) * 0.36
        bx.bar(X, v[:, 0], width=0.33, color=c, label=s)
        bx.vlines(X[1:], v[1:, 1], v[1:, 2], color=INK, lw=1, alpha=0.7)
        [
            bx.text(a, m + 0.06 if i == 0 else hh + 0.05, f"{m:.1f}", ha="center", fontsize=8.5)
            for i, (a, m, hh) in enumerate(zip(X, v[:, 0], v[:, 2]))
        ]
        Z.append(v)
    print("same amount of medicine, people", n, "benefit", np.round(Z[0], 2).tolist(), "side effects", np.round(Z[1], 2).tolist())
    bx.set_xticks(range(5))
    bx.set_xticklabels([f"{a}\n{d}" for a, d in zip(lab, ["full dose", "two thirds", "half", "a third", "a quarter"])], fontsize=8.5)
    bx.set_ylim(0, 3.7)
    bx.grid(axis="y", color=GRID, lw=0.7)
    bx.set_xlabel("People treated with the amount\nthat one person takes at the full dose")
    bx.set_ylabel("Total over all people, full dose = 1")
    bx.legend(frameon=False, loc="upper left", fontsize=9)
    title(bx, "b", "What the same amount achieves", x=-0.1)
    U = pd.read_csv(RESULTS / "doses_people_take.csv").set_index("group")
    L = [
        ("highest dose or more", "The highest\napproved dose", BLUE),
        ("between half and highest", "Between", GREY),
        ("about half", "About half\nof it", AQUA),
        ("less than half", "Less", AQUA),
    ]
    for i, (k, t, c) in enumerate(L):
        v = U.loc[k]
        cx.barh(i, v.share, height=0.55, color=c)
        cx.hlines(i, v.lo, v.hi, color=INK, lw=1.2, alpha=0.75)
        cx.text(v.hi + 0.012, i, f"{100 * v.share:.0f}%", va="center", fontsize=9.5)
    cx.set_yticks(range(4))
    cx.set_yticklabels([q[1] for q in L], color=INK)
    cx.set_ylim(3.6, -0.6)
    cx.set_xlim(0, 0.46)
    pct(cx, [0, 0.1, 0.2, 0.3, 0.4], "x")
    cx.grid(axis="x", color=GRID, lw=0.7)
    cx.tick_params(axis="y", length=0)
    cx.spines["left"].set_visible(False)
    cx.set_xlabel("Share of the people on each of 29 medicines,\nUnited States, 2024")
    title(cx, "c", "Doses people take", x=-0.42)
    save(fig, "fig6_curves_supply_and_use")
