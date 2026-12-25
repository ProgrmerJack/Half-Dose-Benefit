"""Extended Data Fig. 2: extra cases of single side effects that stay at half of the highest dose.

Reads   results/side_effects_by_name.csv; data/derived/highest_dose.pkl
Writes  figures/output/ed_fig2_side_effects.png and .pdf
"""

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from style import BLUE, GRID, INK, ORANGE, SOFT, save
from paths import DERIVED, RESULTS
import share_kept

if __name__ == "__main__":
    R = pd.read_csv(RESULTS / "side_effects_by_name.csv")
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    y = np.arange(len(R))
    ax.axvline(1, color=INK, lw=1)
    mb = share_kept.share(pd.read_pickle(DERIVED / "highest_dose.pkl").query("x>=.42 and x<.58"))[0]
    ax.plot([mb, mb], [-0.7, len(R) - 0.55], color=BLUE, lw=1.2, ls=(0, (4, 3)))
    ax.hlines(y, R.lo, R.hi, color=ORANGE, lw=1.6, alpha=0.6)
    ax.scatter(R.half, y, s=44, color=ORANGE, edgecolor="white", linewidth=1.3, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels([s[0].upper() + s[1:] for s in R.g], color=INK)
    ax.set_xlim(-0.1, 1.35)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1, 1.25])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%", "125%"])
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.7, len(R) + 0.2)
    ax.text(mb, len(R) - 0.25, "benefit", color=INK, ha="center", fontsize=8.5)
    ax.set_xlabel("Extra cases over placebo that stay at half of the highest dose")
    [ax.text(1.38, i, f"{int(n):,}", fontsize=8, color=SOFT, va="center") for i, n in enumerate(R.trials)]
    ax.text(1.38, len(R) - 0.2, "trials", fontsize=8, color=SOFT)
    save(fig, "ed_fig2_side_effects")
