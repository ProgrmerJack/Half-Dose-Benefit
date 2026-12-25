"""Extended Data Fig. 1: how many trials went from the register into each analysis.

Reads   data/derived/trials.pkl, direct_comparison_trials.pkl, comparisons.pkl, highest_dose.pkl, approved_dose.pkl,
        approved_dose_side_effects.pkl, medicines.pkl and cancer_times.pkl; data/readings/; results/deaths_and_serious_events.csv
        and already_well.csv
Writes  figures/output/ed_fig1_flow_of_trials.png and .pdf
"""

import json
import pathlib
import sys

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from style import INK, SOFT, save
from paths import DERIVED, READINGS, RESULTS
import trial_readings

if __name__ == "__main__":
    rd = lambda n: pd.read_pickle(DERIVED / n)
    T, ID, PA, M, A = (
        rd("trials.pkl"),
        rd("direct_comparison_trials.pkl"),
        rd("comparisons.pkl"),
        rd("highest_dose.pkl"),
        rd("approved_dose.pkl"),
    )
    drug = rd("medicines.pkl").set_index("nct").drug
    n = lambda P: P.nct.nunique()
    med = lambda P: drug.reindex(P.nct.unique()).nunique()
    half = lambda P, hi=0.6: P[(P.x >= 0.42) & (P.x < hi)]
    clear = PA[PA.zt.abs() > 3.3].nct.unique()
    V = trial_readings.verdicts().reindex(clear)
    out = dict(
        ratio=(V.dose_ok != True).sum(),
        fair=(V.fair != True).sum(),
        goal=((V.benefit != True) | V.index.isin(trial_readings.TROUBLE)).sum(),
        test=V.kind.isin(["challenge", "antibody"]).sum(),
    )
    S = A[A.zt.abs() > 3.3]
    left = (pd.read_csv(READINGS / "direction.csv").better == 0).sum()
    D = pd.read_csv(RESULTS / "deaths_and_serious_events.csv").set_index(["what", "group"]).trials
    read = lambda name: pd.DataFrame([json.loads(q) for q in open(READINGS / name)])
    C1, C2, CT = read("cancer.jsonl"), read("cancer_time.jsonl"), rd("cancer_times.pkl")
    side = n(half(rd("approved_dose_side_effects.pkl")))
    well = pd.read_csv(RESULTS / "already_well.csv").set_index("group").trials.dropna().astype(int)
    fig, ax = plt.subplots(figsize=(11.6, 7.9))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def box(x, y, w, h, text, face="white", edge="#8a8a8a", size=9, weight="normal"):
        ax.add_patch(
            matplotlib.patches.FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", facecolor=face, edgecolor=edge, linewidth=1
            )
        )
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, fontweight=weight, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#6d6d6d", lw=1.1, shrinkA=0, shrinkB=0))

    pale, warm = "#e9f2fd", "#fdeee6"
    box(28, 91, 44, 8, f"ClinicalTrials.gov, 22 December 2026\n{len(ID):,} randomized trials with posted results", weight="bold")
    box(4, 77, 52, 8, f"{len(T):,} trials mention a placebo, vehicle or sham")
    box(70, 77, 28, 8, f"{len(ID) - len(T):,} other trials of drugs\nor biological products")
    arrow(40, 91, 30, 85)
    arrow(62, 91, 84, 85)
    box(4, 62, 40, 9, f"{n(PA):,} trials: two or more doses of one medicine\nagainst placebo, main outcome usable")
    arrow(24, 77, 24, 71)
    ax.text(45, 66.5, f"left out: {len(T) - n(PA):,}\n(no two such doses,\nor numbers not usable)", fontsize=8, color=SOFT, va="center")
    box(1, 46, 24, 10, f"Highest dose tested\nclearly works in {len(clear):,} trials,\neach read", face=pale)
    box(29, 46, 27, 10, f"Approved dose and another dose\nin {n(A)} trials ({left} more left out:\nmain outcome no benefit)", face=pale)
    arrow(16, 62, 13, 56)
    arrow(34, 62, 42, 56)
    ax.text(
        1,
        40.2,
        f"left out on reading: {len(clear) - n(M)}\n(wrong ratio of doses {out['ratio']},\nmore than the dose differs {out['fair']},\nno clear benefit {out['goal']}, challenge\ntests or vaccines {out['test']})",
        fontsize=8,
        color=SOFT,
        va="center",
    )
    box(1, 25, 24, 9, f"{n(M)} trials,\n{len(M):,} comparisons of doses", face=pale)
    arrow(23.4, 46, 23.4, 34)
    box(1, 10, 24, 9, f"Half of the highest dose:\n{n(half(M, 0.58))} trials", face=pale, weight="bold")
    arrow(13, 25, 13, 19)
    box(29, 25, 13, 13, f"Approved dose\nclearly works:\n{n(S)} trials,\n{med(S)} medicines", face=pale)
    box(43.5, 25, 12.5, 13, f"Half of it,\nany result:\n{n(half(A))} trials,\n{med(half(A))} medicines", face=pale)
    arrow(36, 46, 35.5, 38)
    arrow(49, 46, 49.7, 38)
    box(29, 10, 13, 9, f"Half of it:\n{n(half(S))} trials,\n{med(half(S))} medicines", face=pale, weight="bold")
    arrow(35.5, 25, 35.5, 19)
    box(43.5, 10, 12.5, 9, "Test as a\nnew medicine", face=pale, weight="bold")
    arrow(49.7, 25, 49.7, 19)
    right = lambda y: arrow(97.5, y, 95, y)
    left_ = lambda y: arrow(60, y, 62, y)
    line = lambda x, y: ax.plot(x, y, color="#6d6d6d", lw=1.1, solid_capstyle="butt", zorder=0)
    line([56, 60, 60], [81, 81, 21.5])
    line([97.5, 97.5], [77, 21.5])
    box(
        62,
        66.5,
        33,
        8,
        f"People already well: {well['found by the search of words']} trials\nfound by their words, {well['all trials']} used",
        face=pale,
    )
    box(
        62,
        50,
        33,
        13.5,
        f"Two or more doses side by side,\nwith or without placebo\ndeaths: {int(D[('death', 'all')]):,} trials\nserious adverse events: {int(D[('serious event', 'all')]):,} trials",
        face=warm,
    )
    box(62, 36.5, 33, 10, f"Approved dose and half of it,\nside effects by name: {side} trials", face=warm)
    box(
        62,
        10,
        33,
        23,
        f"Cancer (phase 1 excluded)\nresponses: {len(C1)} trials read,\n{int((~C1.use).sum())} left out, {int(C1.use.sum())} used\nmedian times: {len(C2)} more read,\n{int((~C2.use).sum())} left out, {CT.nct.nunique()} trials used",
        face="#e6f7f2",
    )
    [left_(y) for y in (70.5, 56.75, 41.5, 21.5)]
    [right(y) for y in (56.75, 21.5)]
    for x, t in (
        (13, "Benefit, highest dose = 100%"),
        (42.5, "Benefit, approved dose = 100%"),
        (78.5, "People already well, harm, cancer"),
    ):
        ax.text(x, 5.5, t, ha="center", fontsize=9.5, fontweight="bold", color=INK)
    save(fig, "ed_fig1_flow_of_trials")
