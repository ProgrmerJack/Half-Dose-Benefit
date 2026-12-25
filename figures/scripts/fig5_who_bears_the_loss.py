"""Fig. 5: the spread between patients at half the dose, the easiest against the hardest goal, and people who were already well.

Reads   results/spread_between_patients.csv, easy_and_hard_goals.csv, already_well.csv and already_well_trials.csv
Writes  figures/output/fig5_who_bears_the_loss.png and .pdf
"""

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from style import AQUA, BLUE, GRID, INK, NAVY, ORANGE, SOFT, hundred, pct, save, title
from paths import RESULTS

if __name__ == "__main__":
    fig = plt.figure(figsize=(9.6, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.42, 1], width_ratios=[1.3, 0.86], wspace=0.5, hspace=0.44)
    ax, bx, cx, dx = (fig.add_subplot(gs[i, j]) for i in (0, 1) for j in (0, 1))
    p = cx.get_position()
    cx.set_position([p.x0 - 0.062, p.y0, p.width + 0.068, p.height])
    cx.set_anchor("NW")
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
    for g, c, n, off in (("half the dose", BLUE, "half the dose", -0.02), ("a third or less", AQUA, "a third or less", 0.02)):
        r = G.loc[g]
        bx.plot(X + off, [r.easy, r.hard], color=c, lw=2, zorder=3)
        bx.vlines(X + off, [r.easy_lo, r.hard_lo], [r.easy_hi, r.hard_hi], color=c, lw=1.7, alpha=0.55)
        bx.scatter(X + off, [r.easy, r.hard], s=56, color=c, edgecolor="white", linewidth=1.4, zorder=4)
        bx.plot(X + off, [r.easy] * 2, color=ORANGE, lw=1.2, ls=(0, (4, 3)), zorder=2)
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
    w = pd.read_csv(RESULTS / "already_well.csv").set_index("group").loc["all trials"]
    n0, nh, nf = [int(round(w[k])) for k in ("without", "half", "full")]
    for i, (v, t) in enumerate(((n0, "stopped"), (nh, "halved the dose"), (nf, "kept the full dose"))):
        hundred(cx, i * 14.2, v, (n0, nh), t, size=9.5)
    cx.set_xlim(-0.8, 38.4)
    cx.set_ylim(9.7, -5)
    cx.axis("off")
    cx.set_aspect("equal")
    title(cx, "c", "Of 100 people who were well, those who stayed well")
    T = pd.read_csv(RESULTS / "already_well_trials.csv")
    T = T[T.z > 2]
    share, lo, hi = T.eh / T.ef, -0.12, 1.42
    dx.axhspan(w.lo, w.hi, color=BLUE, alpha=0.13, lw=0)
    dx.axhline(w.share, color=BLUE, lw=1.4)
    dx.axhline(1, color=INK, lw=0.8)
    dx.scatter(T.z, share, s=9 + 5 * np.minimum(T.z, 15), color=NAVY, edgecolor="white", linewidth=0.9, zorder=3)
    for n, (x, y, h) in dict(baricitinib=(0.5, 0, "left"), abrocitinib=(0.9, -0.13, "right")).items():
        q = T[T.medicine == n].iloc[0]
        dx.text(q.z + x, q.eh / q.ef + y, n, fontsize=8, color=SOFT, ha=h, va="center")
    dx.text(18.8, w.share - 0.015, f"all 32 trials: {100 * w.share:.0f}%", fontsize=8.5, color=BLUE, ha="right", va="top")
    dx.set_xlim(1, 19)
    dx.set_ylim(lo, hi)
    pct(dx, [0, 0.5, 1])
    dx.set_xticks([2, 5, 10, 15])
    dx.grid(axis="y", color=GRID, lw=0.7)
    dx.set_xlabel("Effect of the full dose, in standard errors")
    dx.set_ylabel("Share of the benefit that\nhalf of the dose keeps")
    title(dx, "d", "Trial by trial", x=-0.34)
    print("figure 5c:", n0, nh, nf, "; 5d:", len(T), "trials, beyond the axis:", int(((share < lo) | (share > hi)).sum()))
    save(fig, "fig5_who_bears_the_loss")
