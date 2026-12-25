"""Fig. 1: what each half of the approved dose brings, in shares and in patients; every single comparison; and the forecast.

Reads   data/derived/approved_dose.pkl and approved_dose_side_effects.pkl; results/of_100_patients.csv and forecast.csv
Writes  figures/output/fig1_half_the_dose.png and .pdf
"""

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from style import AQUA, BLUE, GREY, GRID, INK, ORANGE, SOFT, averages, pct, save, title
from paths import DERIVED, RESULTS
import share_kept

if __name__ == "__main__":
    B = pd.read_pickle(DERIVED / "approved_dose.pkl")
    B = B[B.zt.abs() > 3.3]
    S = pd.read_pickle(DERIVED / "approved_dose_side_effects.pkl")
    qb, qs = averages(B), averages(S)
    fig = plt.figure(figsize=(11.6, 7.7))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 2.3], hspace=0.3)
    g1 = gs[0].subgridspec(1, 2, width_ratios=[1.12, 1], wspace=0.13)
    g2 = gs[1].subgridspec(1, 2, width_ratios=[1.62, 1], wspace=0.25)
    hx, px, ax, bx = fig.add_subplot(g1[0]), fig.add_subplot(g1[1]), fig.add_subplot(g2[0]), fig.add_subplot(g2[1])
    m = pd.read_csv(RESULTS / "of_100_patients.csv").set_index("group").loc["goal, all trials"]
    n0, nh, nf = [int(round(m[k])) for k in ("placebo", "half", "full")]
    X, Y = np.meshgrid(np.arange(10), np.arange(10))
    X, Y = X.ravel(), Y.ravel()
    NAVY = "#0b3d7a"
    for i, (v, t) in enumerate(((n0, "placebo"), (nh, "half the dose"), (nf, "approved dose"))):
        k = np.arange(100)
        c = np.where(k < n0, GREY, np.where(k < min(v, nh), BLUE, NAVY))
        on = k < v
        x0 = i * 14.2
        px.scatter(X[~on] + x0, Y[~on], s=17, color="#e6e6e6", lw=0)
        px.scatter(X[on] + x0, Y[on], s=17, color=c[on], lw=0)
        px.text(x0 + 4.5, -3.9, f"{v}", ha="center", va="center", fontsize=17, fontweight="bold")
        px.text(x0 + 4.5, -1.9, t, ha="center", va="center", fontsize=10, color=SOFT)
    px.set_xlim(-0.8, 38.4)
    px.set_ylim(9.7, -5)
    px.axis("off")
    px.set_aspect("equal")
    px.set_title("b   Of 100 patients, those who reach the goal", loc="left", fontsize=10.5, fontweight="bold", color=INK, pad=15)
    print("figure 1b:", n0, nh, nf, int(m.trials), "trials")
    for y, P, c, n in ((1, B, BLUE, "Benefit"), (0, S, ORANGE, "Side effects")):
        d = P[(P.x >= 0.42) & (P.x < 0.6)]
        v, l, u, k = share_kept.share(d)
        hx.barh(y, v - 0.0012, height=0.62, color=c)
        hx.barh(y, 1 - v - 0.0012, left=v + 0.0012, height=0.62, color=c, alpha=0.3)
        hx.text(v / 2, y, f"{100 * v:.0f}%", ha="center", va="center", color="white", fontsize=17, fontweight="bold")
        hx.text((1 + max(u, v)) / 2, y, f"{100 * (1 - v):.0f}%", ha="center", va="center", fontsize=15, fontweight="bold")
        hx.hlines(y, l, u, color=INK, lw=1.6)
        hx.vlines([l, u], y - 0.08, y + 0.08, color=INK, lw=1.6)
        print("figure 1a:", n, "%.3f [%.3f, %.3f]" % (v, l, u), k, "trials")
    hx.text(0.0, 1.46, "first half of the dose", fontsize=10, color=SOFT, va="bottom")
    hx.text(1, 1.46, "second half", fontsize=10, color=SOFT, ha="right", va="bottom")
    hx.set_xlim(0, 1)
    hx.set_ylim(-0.62, 1.95)
    hx.set_yticks([1, 0])
    hx.set_yticklabels(["Benefit", "Side effects"], fontsize=11, color=INK)
    hx.set_xticks([])
    hx.tick_params(length=0)
    [hx.spines[k].set_visible(False) for k in ("left", "bottom")]
    title(hx, "a", "What each half of the approved dose brings")
    D = B[(B.x >= 0.03) & (B.x < 6)].copy()
    D["s"] = D.a / D.b
    D["w"] = D.b.abs()
    j = np.random.default_rng(11).normal(0, 0.028, len(D))
    lo, hi = -0.42, 2.32
    y = D.s.clip(lo + 0.03, hi - 0.03)
    out = (D.s < lo) | (D.s > hi)
    ax.scatter((D.x * np.exp(j))[~out], y[~out], s=3 + 3.1 * D.w[~out], color=BLUE, alpha=0.2, lw=0, zorder=2)
    ax.scatter((D.x * np.exp(j))[out], y[out], s=14, marker="x", color=BLUE, alpha=0.5, lw=0.9, zorder=2)
    i = np.searchsorted(qb[:, 0], 1)
    ax.plot(np.insert(qb[:, 0], i, 1.0), np.insert(qb[:, 1], i, 1.0), color=INK, lw=1.3, zorder=4)
    ax.vlines(qb[:, 0], qb[:, 2], qb[:, 3], color=INK, lw=2.2, zorder=4)
    ax.scatter(qb[:, 0], qb[:, 1], s=54, color=INK, edgecolor="white", linewidth=1.4, zorder=5)
    ax.scatter([1], [1], s=70, color="white", edgecolor=INK, linewidth=1.8, zorder=6)
    q = qs * np.array([1.03, 1, 1, 1, 1])
    i = np.searchsorted(q[:, 0], 1)
    ax.plot(np.insert(q[:, 0], i, 1.0), np.insert(q[:, 1], i, 1.0), color=ORANGE, lw=1.5, zorder=3)
    ax.vlines(q[:, 0], q[:, 2], np.minimum(q[:, 3], hi), color=ORANGE, lw=1.5, alpha=0.7, zorder=3)
    ax.scatter(q[:, 0], q[:, 1], s=42, color=ORANGE, edgecolor="white", linewidth=1.3, zorder=4)
    for yy, c, t in ((2.17, INK, "benefit, average"), (2.0, ORANGE, "side effects, average"), (1.83, BLUE, "benefit, single comparisons")):
        ax.scatter(
            [0.039],
            [yy],
            s=44 if c != BLUE else 34,
            color=c,
            alpha=1 if c != BLUE else 0.35,
            edgecolor="white",
            linewidth=1.2 if c != BLUE else 0,
        )
        ax.text(0.0435, yy, t, fontsize=8.8, va="center", bbox=dict(facecolor="white", edgecolor="none", pad=1.2))
    h = qb[np.argmin(np.abs(qb[:, 0] - 0.5))]
    ax.annotate(
        f"half the dose: {100 * h[1]:.0f}%",
        (h[0], h[1]),
        (0.3, 1.47),
        ha="center",
        va="center",
        fontsize=9,
        arrowprops=dict(arrowstyle="-", color=INK, lw=0.9, shrinkB=6),
    )
    ax.annotate(
        "highest\napproved dose",
        (1, 1),
        (1.0, 0.16),
        ha="center",
        va="center",
        fontsize=9,
        arrowprops=dict(arrowstyle="-", color="#9a9a9a", lw=0.8, shrinkB=7),
    )
    ax.axhline(1, color="#bdbdbd", lw=0.8, zorder=1)
    ax.axhline(0, color="#bdbdbd", lw=0.8, zorder=1)
    ax.text(0.036, 0.03, "no effect", fontsize=8, color=SOFT, va="bottom")
    ax.set_xscale("log", base=2)
    ax.set_xticks([0.0625, 0.125, 0.25, 0.5, 1, 2, 4])
    ax.set_xticklabels(["1/16", "one\neighth", "a\nquarter", "half", "full", "double", "four\ntimes"])
    ax.minorticks_off()
    ax.set_xlim(0.034, 6.2)
    ax.set_ylim(lo, hi)
    pct(ax, [0, 0.5, 1, 1.5, 2])
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_xlabel("Dose, relative to the highest dose on the US label")
    ax.set_ylabel("Share of the effect at the approved dose")
    title(ax, "c", f"Every comparison in {D.nct.nunique()} trials (approved dose = 100%)")
    print("figure 1c:", D.nct.nunique(), "trials,", len(D), "comparisons, beyond the scale", int(out.sum()))
    F = pd.read_csv(RESULTS / "forecast.csv")
    bx.plot([0.4, 1], [0.4, 1], color="#9a9a9a", lw=1, ls=(0, (4, 3)), zorder=1)
    bx.hlines(F.later, F.early_lo, F.early_hi, color=AQUA, lw=1.5, alpha=0.55)
    bx.vlines(F.early, F.later_lo, F.later_hi, color=AQUA, lw=1.5, alpha=0.75)
    bx.scatter(F.early, F.later, s=62, color=AQUA, edgecolor="white", linewidth=1.5, zorder=3)
    for r, (dx, dy, ha) in zip(
        F.itertuples(),
        (
            (-0.012, -0.022, "right"),
            (0.009, -0.034, "left"),
            (0.011, -0.02, "left"),
            (-0.011, 0.022, "right"),
            (0.012, -0.022, "left"),
            (-0.012, 0.022, "right"),
        ),
    ):
        bx.text(r.early + dx, r.later + dy, r.dose, ha=ha, va="center", fontsize=9)
    bx.set_xlim(0.48, 0.98)
    bx.set_ylim(0.48, 0.98)
    pct(bx, [0.5, 0.6, 0.7, 0.8, 0.9], "x")
    pct(bx, [0.5, 0.6, 0.7, 0.8, 0.9])
    bx.grid(color=GRID, lw=0.7)
    bx.set_xlabel("Benefit kept, foretold by trials begun before 2014")
    bx.set_ylabel("Benefit kept in later trials of other medicines")
    title(bx, "d", "Forecast (highest dose tested = 100%)")
    save(fig, "fig1_half_the_dose")
