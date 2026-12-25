"""The highest dose recommended on the US label, matched to each trial, and side effects at other doses set against it."""

import re

import numpy as np
import pandas as pd

from paths import DERIVED
from label_doses import DOSES, WRONG_MATCHES


def approved_doses():
    """nct -> amount, times per day, usual amount, medicine; the first use whose words stand in the illness, the title or the groups"""
    D = pd.read_pickle(DERIVED / "medicines.pkl")
    T = pd.read_pickle(DERIVED / "trials.pkl").set_index("nct")
    o = []
    for r in D[D.drug.isin(DOSES) & ~D.nct.isin(WRONG_MATCHES)].itertuples():
        t = " ".join((T.cond[r.nct] + " | " + T.mesh[r.nct] + " | " + T.title[r.nct] + " | " + r.arms).lower().split())
        if re.search(r"healthy", T.cond[r.nct], re.I) and not re.search(r"\|", T.cond[r.nct]):
            continue
        for rx, a, f, u in DOSES[r.drug]:
            if re.search(rx, t):
                if a is not None:
                    o.append((r.nct, r.drug, a, f, u, r.arms))
                break
    return pd.DataFrame(o, columns="nct drug amount times usual arms".split()).set_index("nct")


def on_scale_of_trial(A, n, freq, unit, what="amount"):
    """the label dose on the scale of the trial's numbers: per day if the groups differ in frequency or the unit says so, else per administration"""
    a, f = A.at[n, what], A.at[n, "times"]
    if f == 0:
        return a if freq != 0 else np.nan
    if freq == 0 or str(unit).endswith("/day"):
        return a * f
    return a * f / freq if freq is not None and freq == freq and freq > 0 else a


def side_effects_against_approved(E, A, tol=1.26, people=True):
    """E: nct, dose, e1, n1, e0, n0 (one side effect or one reason to stop)"""
    o = []
    for n, D in E[E.nct.isin(A.index)].groupby("nct"):
        d = D.groupby("dose", as_index=False).first()
        if len(d) < 2:
            continue
        top = on_scale_of_trial(A, n, D.freq.iloc[0], D.unit.iloc[0])
        q = np.abs(np.log(d.dose / top)) if top == top else d.dose * 0 + 9
        i = q.idxmin()
        if not q[i] <= np.log(tol):
            continue
        t = d.loc[i]
        p0 = t.e0 / t.n0
        for r in d.drop(i).itertuples():
            w = 1 / (0.5 * (1 / r.n1 + 1 / t.n1) + 1 / t.n0)
            o.append(
                (
                    n,
                    r.dose / t.dose,
                    (r.e1 / r.n1 - p0) * w,
                    (t.e1 / t.n1 - p0) * w,
                    r.e1 / r.n1,
                    t.e1 / t.n1,
                    p0,
                    1 / (1 / r.n1 + 1 / t.n1 + 1 / t.n0),
                )
            )
    return pd.DataFrame(o, columns="nct x a b pl pt p0 w".split())
