"""Fig. 2: half the approved dose tested as if it were a new medicine, and what single trials can see.

Reads   results/half_as_a_new_medicine.csv and tests_passed.csv
Writes  figures/output/fig2_as_a_new_medicine.png and .pdf
"""

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from style import AQUA, BLUE, GREY, GRID, INK, SOFT, pct, save, title
from paths import RESULTS

if __name__ == "__main__":
    G = pd.read_csv(RESULTS / "half_as_a_new_medicine.csv")
    G = G[G.zf > 1.96].sort_values("lo", ascending=False).reset_index(drop=True)
    ok = G.passes.astype(bool).values
    fig, (ax, cx) = plt.subplots(1, 2, figsize=(12.6, 4.9), gridspec_kw=dict(width_ratios=[2.35, 1], wspace=0.6))
    x = np.arange(len(G))
    lo, hi = -0.3, 1.75
    ax.axhspan(0.5, hi, color=BLUE, alpha=0.05, lw=0)
    ax.axhline(1, color="#9a9a9a", lw=0.9)
    ax.axhline(0.5, color=INK, lw=1.3)
    for k, c in ((ok, BLUE), (~ok, GREY)):
        ax.vlines(x[k], G.lo[k].clip(lower=lo), G.hi[k].clip(upper=hi), color=c, lw=2, alpha=0.5)
        ax.scatter(x[k], G.share[k], s=17, color=c, edgecolor="white", linewidth=0.5, zorder=4)
    n = int(ok.sum())
    ax.set_xlim(-1.5, len(G) + 0.5)
    ax.set_ylim(lo, hi)
    ax.set_yticks([0, 0.5, 1, 1.5])
    ax.set_yticklabels(["0%", "50%", "100%", "150%"])
    ax.set_xticks([])
    ax.set_ylabel("Benefit kept by half of the approved dose")
    ax.set_xlabel(f"{len(G)} medicines whose approved dose beats placebo, in the order of the lower limit")
    [
        ax.text(len(G) + 1.6, y, t, fontsize=9, va="center", ha="left", color=c)
        for y, t, c in ((1, "as good as\nthe full dose", SOFT), (0.5, "least commonly\nasked of a\nnew medicine", INK))
    ]
    [
        ax.text(-0.4, y, t, fontsize=10, color=c, fontweight="bold", va="center")
        for y, t, c in (
            (0.33, f"{n} medicines: shown to keep more than half", BLUE),
            (0.16, f"{len(G) - n} medicines: the trials cannot tell", GREY),
            (-0.01, "no medicine: shown to keep less than half", INK),
        )
    ]
    assert (G.hi < 0.5).sum() == 0
    title(ax, "a", "Half the dose, tested as if it were a new medicine", x=-0.08)
    print("figure 2a:", n, "of", len(G), "cut off below or above", int((G.lo < lo).sum()), int((G.hi > hi).sum()))
    W = pd.read_csv(RESULTS / "tests_passed.csv").set_index("what")
    R = (
        ("approved dose passes", BLUE, "The approved dose\nbeats placebo"),
        ("half passes", AQUA, "Half of it\nbeats placebo"),
        ("approved dose better than half of it", GREY, "The approved dose\nbeats half of it"),
    )
    N = int(W.loc["half passes"].of)
    for i, (k, c, t) in enumerate(R):
        v = W.loc[k]
        cx.barh(i, v.share, height=0.52, color=c)
        cx.hlines(i, v.lo, v.hi, color=INK, lw=1.2, alpha=0.75)
        cx.text(v.hi + 0.03, i, f"{int(v.n)}", va="center", fontsize=9.5)
    cx.set_yticks(range(3))
    cx.set_yticklabels([r[2] for r in R], color=INK)
    cx.set_ylim(2.55, -0.55)
    cx.set_xlim(0, 1.08)
    pct(cx, [0, 0.25, 0.5, 0.75, 1], "x")
    cx.grid(axis="x", color=GRID, lw=0.7)
    cx.tick_params(axis="y", length=0)
    cx.spines["left"].set_visible(False)
    cx.set_xlabel(f"Share of the {N} trials with both doses")
    title(cx, "b", "What single trials can see", x=-0.52)
    save(fig, "fig2_as_a_new_medicine")
