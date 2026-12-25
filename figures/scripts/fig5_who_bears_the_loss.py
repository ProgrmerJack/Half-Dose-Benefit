"""Fig. 5: the spread between patients at half the dose, and the easiest against the hardest goal.

Reads   results/spread_between_patients.csv and easy_and_hard_goals.csv
Writes  figures/output/fig5_who_bears_the_loss.png and .pdf
"""

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from style import AQUA, BLUE, GRID, INK, ORANGE, SOFT, pct, save, title
from paths import RESULTS

if __name__ == "__main__":
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.6, 4.5), gridspec_kw=dict(width_ratios=[1.3, 0.86], wspace=0.5))
    T = pd.read_csv(RESULTS / "spread_between_patients.csv").iloc[:4]
    x = np.arange(4)
    ax.axhline(1, color=INK, lw=1)
    ax.vlines(x - 0.09, T.lo, T.hi, color=BLUE, lw=1.8, alpha=0.6)
    ax.scatter(x - 0.09, T.ratio, s=58, color=BLUE, edgecolor="white", linewidth=1.4, zorder=4)
    ax.scatter(x + 0.09, T.few_lose_all, s=48, marker="D", facecolor="white", edgecolor=ORANGE, linewidth=1.7, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{n}\n{int(k)} trials" for n, k in zip(["below 0.5", "0.5 to 1", "1 to 2", "above 2"], T.trials)], fontsize=8.5)
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(0.88, 1.56)
    ax.set_yticks([0.9, 1, 1.1, 1.2, 1.3, 1.4])
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_xlabel("Effect of the full dose, in spreads between patients")
    ax.set_ylabel("Spread between patients on half the dose\n(on the full dose = 1)")
    title(ax, "a", "No few who lose everything", x=-0.17)
    for yy, mk, c, t in ((1.515, "o", BLUE, "found"), (1.46, "D", ORANGE, "expected if a few lost everything")):
        ax.scatter(
            [-0.34], [yy], s=44, marker=mk, facecolor=c if mk == "o" else "white", edgecolor="white" if mk == "o" else c, linewidth=1.5
        )
        ax.text(-0.2, yy, t, va="center", fontsize=9)
    G = pd.read_csv(RESULTS / "easy_and_hard_goals.csv").set_index("group")
    X = np.array([0, 1.0])
    for g, c, n, dx in (("half the dose", BLUE, "half the dose", -0.02), ("a third or less", AQUA, "a third or less", 0.02)):
        r = G.loc[g]
        bx.plot(X + dx, [r.easy, r.hard], color=c, lw=2, zorder=3)
        bx.vlines(X + dx, [r.easy_lo, r.hard_lo], [r.easy_hi, r.hard_hi], color=c, lw=1.7, alpha=0.55)
        bx.scatter(X + dx, [r.easy, r.hard], s=56, color=c, edgecolor="white", linewidth=1.4, zorder=4)
        bx.plot(X + dx, [r.easy] * 2, color=ORANGE, lw=1.2, ls=(0, (4, 3)), zorder=2)
        bx.text(0.5, (r.easy + r.hard) / 2 - 0.075, n, ha="center", fontsize=8.8)
    bx.text(0.53, G.loc["half the dose"].easy + 0.012, "if a few lost everything", fontsize=8, color=SOFT, ha="center", va="bottom")
    bx.set_xlim(-0.25, 1.25)
    bx.set_ylim(0.35, 1)
    pct(bx, [0.4, 0.6, 0.8, 1])
    bx.set_xticks([0, 1])
    bx.set_xticklabels(["easiest\ngoal", "hardest\ngoal"])
    bx.grid(axis="y", color=GRID, lw=0.7)
    bx.set_ylabel("Extra patients who reach the goal,\nshare of the full dose")
    title(bx, "b", "The highest goals lose most", x=-0.34)
    save(fig, "fig5_who_bears_the_loss")
