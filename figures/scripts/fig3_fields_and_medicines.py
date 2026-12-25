"""Fig. 3: the share of the benefit kept at half the dose, by field of medicine and by medicine.

Reads   results/fields.csv, medicines.csv and cancer_responses.csv; data/derived/highest_dose.pkl and approved_dose.pkl
Writes  figures/output/fig3_fields_and_medicines.png and .pdf
"""

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from style import AQUA, BLUE, SOFT, forest, save, title
from paths import DERIVED, RESULTS
import share_kept

if __name__ == "__main__":
    B = pd.read_pickle(DERIVED / "approved_dose.pkl")
    B = B[B.zt.abs() > 3.3]
    D = pd.read_csv(RESULTS / "fields.csv").sort_values("half", ascending=False).reset_index(drop=True)
    A = pd.read_csv(RESULTS / "medicines.csv")
    A = A[(A.half_hi - A.half_lo) < 0.25].sort_values("half", ascending=False).reset_index(drop=True)
    fig, (ax, b1, b2) = plt.subplots(1, 3, figsize=(11.6, 7.6), gridspec_kw=dict(width_ratios=[1.15, 1, 1], wspace=0.66))
    mh = share_kept.share(pd.read_pickle(DERIVED / "highest_dose.pkl").query("x>=.42 and x<.58"))[0]
    ma = share_kept.share(B[(B.x >= 0.42) & (B.x < 0.6)])[0]
    K = pd.read_csv(RESULTS / "cancer_responses.csv")
    K = K[(K.kind == "alone") & (K.dose == "half")].iloc[0]
    D = (
        pd.concat(
            [
                D.assign(c=False),
                pd.DataFrame([dict(field="Cancer: response", half=K.ratio, lo=K.lo, hi=K.hi, trials=int(K.trials), c=True)]),
            ]
        )
        .sort_values("half", ascending=False)
        .reset_index(drop=True)
    )
    forest(ax, D.field.str.replace("'", "’"), D.half, D.lo, D.hi.clip(upper=1.1), [AQUA if c else BLUE for c in D.c], D.trials, mark=mh)
    [ax.get_yticklabels()[i].set_fontweight("bold") for i in np.where(D.c)[0]]
    ax.text(1.14, -0.95, "trials", fontsize=7.5, color=SOFT)
    title(ax, "a", "By field (highest dose tested = 100%)", x=-0.42)
    ax.set_xlabel("Benefit kept at half of the\nhighest dose tested")
    h = (len(A) + 1) // 2
    N = {"dimethyl": "Dimethyl fumarate", "zirconium cyclosilicate": "Zirconium silicate", "certolizumab pegol": "Certolizumab"}
    for q, z in ((b1, A[:h]), (b2, A[h:])):
        forest(
            q,
            [N.get(s, s.capitalize()) for s in z.medicine],
            z.half.values,
            z.half_lo.values,
            z.half_hi.values,
            BLUE,
            z.trials.values,
            z.lower_dose_tested.values,
            mark=ma,
        )
        q.set_xlabel("Benefit kept at half of the\nhighest approved dose")
        q.text(1.14, -0.95, "trials", fontsize=7.5, color=SOFT)
    b2.text(0.3, -2.05, "open circle: half or less was not tested,\nworked out from the curve", fontsize=8, color=SOFT, va="center")
    title(b1, "b", "By medicine (approved dose = 100%)", x=-0.5)
    save(fig, "fig3_fields_and_medicines")
