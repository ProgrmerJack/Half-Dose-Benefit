"""Which share of the extra cases of nausea, dizziness, sleepiness and 17 other common side effects stays at a lower dose?

Every trial that treated its dose groups side by side counts, whatever its result. A side effect is left out where it is a symptom of
the illness treated.

Reads   data/derived/adverse_events.pkl and trials.pkl
Writes  data/derived/side_effects.pkl; results/side_effects_by_name.csv (side effects with a clear excess)
Paper   Main text, Side effects fall faster; Extended Data Fig. 2; Supplementary Methods 5; Supplementary Table 22
"""

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, RESULTS
import share_kept
from side_effects import GROUPS, SICK


def pairs(E, sd=True):
    """E: one line per trial and dose with e1,n1,e0,n0 of one side effect"""
    L = []
    for n, D in E.groupby("nct"):
        d = D.groupby("dose", as_index=False).first()
        if len(d) < 2:
            continue
        t = d.iloc[-1]
        p0 = t.e0 / t.n0
        pm = (d.e1.sum() + t.e0 + 0.5) / (d.n1.sum() + t.n0 + 1)
        s = np.sqrt(pm * (1 - min(pm, 0.98))) if sd else 1.0
        for q in d.iloc[:-1].itertuples():
            w = 1 / np.sqrt(0.5 * (1 / q.n1 + 1 / t.n1) + 1 / t.n0) / s if sd else 1 / (0.5 * (1 / q.n1 + 1 / t.n1) + 1 / t.n0)
            L.append((n, q.dose / t.dose, (q.e1 / q.n1 - p0) * w, (t.e1 / t.n1 - p0) * w, q.e1 / q.n1, t.e1 / t.n1, p0, t.n1, t.n0, q.n1))
    return pd.DataFrame(L, columns="nct x a b pl pt p0 nt n0 nl".split())


if __name__ == "__main__":
    E = pd.read_pickle(DERIVED / "adverse_events.pkl")
    T = pd.read_pickle(DERIVED / "trials.pkl").set_index("nct")
    ill = (T.cond + "|" + T.mesh + "|" + T.title).str.lower()
    print(E.nct.nunique(), "trials,", len(E), "lines")
    N = E[(E.ser == 0) & E.nct.isin(share_kept.side_by_side())]
    A = []
    print(f"{'':30s}{'trials':>7s} {'placebo':>8s} {'top':>6s}   half of the top dose        a quarter                   two thirds")
    for g, rx in GROUPS.items():
        D = (
            N[N.term.str.contains(rx, regex=True)]
            .groupby(["nct", "dose"], as_index=False)
            .agg(e1=("e1", "max"), n1=("n1", "max"), e0=("e0", "max"), n0=("n0", "max"))
        )
        D = D[~D.nct.map(ill).str.contains(SICK[g], regex=True)]
        P = pairs(D)
        if len(P) == 0:
            continue
        P["g"] = g
        A.append(P)
        u = P.drop_duplicates("nct")
        f = lambda lo, hi: share_kept.line(P[(P.x >= lo) & (P.x < hi)], n=600)
        print(
            f"{g:30s}{len(u):7d} {100 * np.average(u.p0, weights=u.n0):7.1f}% {100 * np.average(u.pt, weights=u.nt):5.1f}%   {f(0.42, 0.58):28s}{f(0.2, 0.29):28s}{f(0.58, 0.72)}"
        )
    A = pd.concat(A)
    A.to_pickle(DERIVED / "side_effects.pkl")
    print("\nall twenty together")
    for lo, hi, n in share_kept.BINS:
        print(f"   {n:16s}{share_kept.line(A[(A.x >= lo) & (A.x < hi)])}")

    R = []
    for g, D in A.groupby("g"):
        u = D.drop_duplicates("nct")
        s = share_kept.share(D[(D.x >= 0.42) & (D.x < 0.58)])
        R.append((g, *s, 100 * np.average(u.p0, weights=u.n0), 100 * np.average(u.pt, weights=u.nt), u.b.sum() / np.sqrt(len(u))))
    R = pd.DataFrame(R, columns="g half lo hi trials placebo top z".split())
    R[R.z > 5].sort_values("half").to_csv(RESULTS / "side_effects_by_name.csv", index=False, float_format="%.6f")
