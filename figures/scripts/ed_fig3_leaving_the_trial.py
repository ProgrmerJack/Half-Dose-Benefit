"""Extended Data Fig. 3: people who left the trial, on the highest and on lower doses, compared with placebo.

Reads   data/derived/harms.pkl
Writes  figures/output/ed_fig3_leaving_the_trial.png and .pdf
"""

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from style import AQUA, GREY, GRID, INK, SOFT, save
from paths import DERIVED
import side_effects

if __name__ == "__main__":
    rng = np.random.default_rng(5)
    fig, bx = plt.subplots(figsize=(5.6, 4.7))
    Q = pd.read_pickle(DERIVED / "harms.pkl")
    P = side_effects.against_highest_dose(Q, "stopped, any reason")
    P = P[(P.n0 >= 10) & (P.nl >= 10) & (P.nt >= 10)]
    R = []
    for lo, hi, n in (
        (0.075, 0.15, "a tenth"),
        (0.15, 0.29, "a sixth to\na quarter"),
        (0.29, 0.42, "a third"),
        (0.42, 0.58, "half"),
        (0.58, 0.9, "two thirds\nto 0.9"),
    ):
        d = P[(P.x >= lo) & (P.x < hi)].drop_duplicates("nct")
        w = (1 / (1 / d.n0 + 1 / d.nl + 1 / d.nt)).values
        low = (d.el / d.nl - d.e0 / d.n0).values
        top = (d.et / d.nt - d.e0 / d.n0).values
        J = rng.integers(0, len(d), (2000, len(d)))
        g = lambda v: (100 * np.average(v, weights=w), *np.percentile([100 * np.average(v[j], weights=w[j]) for j in J], [2.5, 97.5]))
        R.append((n, len(d), g(low), g(top)))
    for i, (n, k, l, t) in enumerate(R):
        for v, c, o in ((t, GREY, 0.11), (l, AQUA, -0.11)):
            bx.plot([i + o] * 2, v[1:], color=c, lw=1.6, alpha=0.6)
            bx.scatter([i + o], [v[0]], s=56, color=c, edgecolor="white", linewidth=1.5, zorder=4)
        bx.text(i, -3.42, f"{k:,} trials", ha="center", fontsize=8, color=SOFT)
        print(n.replace("\n", " "), k, np.round(l, 2), np.round(t, 2))
    bx.axhline(0, color=INK, lw=1)
    bx.text(4.56, 0, "placebo", ha="left", va="center")
    bx.set_xticks(range(len(R)))
    bx.set_xticklabels([r[0] for r in R])
    bx.set_ylim(-3.6, 4.35)
    bx.set_yticks(range(-3, 4))
    bx.set_xlim(-0.55, 4.5)
    bx.grid(axis="y", color=GRID, lw=0.7)
    bx.set_ylabel("People who left the trial,\npercentage points relative to placebo")
    bx.set_xlabel("Lower dose, relative to the highest dose of the trial")
    bx.set_title("")
    for y, c, s in ((3.98, GREY, "highest dose"), (3.47, AQUA, "lower dose")):
        bx.scatter([-0.38], [y], s=50, color=c)
        bx.text(-0.25, y, s, va="center", fontsize=9.5)
    save(fig, "ed_fig3_leaving_the_trial")
