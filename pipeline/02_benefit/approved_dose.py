"""How much of the benefit and of the side effects of the highest approved dose does another dose have?

The dose that the US label recommends is matched to the groups of each trial (within 26 %). In the trials whose approved dose does not
clearly work, the good direction of the outcome comes from reading its title, never from the result.

Reads   data/derived/effects.pkl, harms.pkl, adverse_events.pkl, trials.pkl and medicines.pkl; data/readings/read_*.jsonl and
        direction.csv; lib/label_doses.py
Writes  data/derived/approved_dose.pkl (benefit) and approved_dose_side_effects.pkl
Paper   Abstract; Fig. 1a and c; Extended Data Table 2; Supplementary Tables 5, 7 and 8
"""

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, READINGS
import share_kept
import side_effects
import trial_readings
from approved import approved_doses, on_scale_of_trial, side_effects_against_approved

rng = np.random.default_rng(8)

BIN = [
    (0.03, 0.075, "a twentieth"),
    (0.075, 0.15, "a tenth"),
    (0.15, 0.22, "a sixth"),
    (0.22, 0.29, "a quarter"),
    (0.29, 0.42, "a third"),
    (0.42, 0.6, "a half"),
    (0.6, 0.8, "two thirds"),
    (1.25, 1.75, "one and a half"),
    (1.75, 2.5, "double"),
    (2.5, 6, "three to five times"),
]

DIR = (
    pd.read_csv(READINGS / "direction.csv").set_index("nct").better
)  # read one by one, for trials in which the approved dose did not clearly work: 1, more of the outcome is better; -1, less is; 0, the outcome is no benefit


def benefit(R, A, V, tol=1.26):
    """dose steps against the arm with the approved dose, first usable main outcome; a and b are positive if the dose did good"""
    R = R[(R.type == "PRIMARY") & (R.back != "unmatched") & (R.dose > 0) & (R.se > 0) & R.nct.isin(A.index)]
    o = []
    seen = set()
    for (n, k), D in R.groupby(["nct", "k"], sort=False):
        if n in seen:
            continue
        for ro in ("reported", "groups"):
            d = D[D.route == ro].groupby("dose", as_index=False).first()
            if len(d) < 2 or d.dose.max() < D.dose.max() * 0.999:
                continue
            seen.add(n)
            top = on_scale_of_trial(A, n, D.freq.iloc[0], D.unit.iloc[0])
            q = np.abs(np.log(d.dose / top)) if top == top else d.dose * 0 + 9
            i = q.idxmin()
            if not q[i] <= np.log(tol):
                break
            t = d.loc[i]
            m = d.se.mean()
            g = DIR.get(n, np.sign(t.eff))
            for r in d.drop(i).itertuples():
                o.append(
                    (
                        n,
                        r.dose / t.dose,
                        *share_kept.terms(g * r.eff / m, g * t.eff / m),
                        r.eff,
                        r.se,
                        t.eff,
                        t.se,
                        t.out,
                        r.arm,
                        t.arm,
                        t.s0 if ro == "groups" else np.nan,
                        m,
                        g,
                        r.dose,
                        t.dose,
                        t.unit,
                        t.scale,
                        ro,
                    )
                )
            break
    P = pd.DataFrame(o, columns="nct x a b e se et st out low ref s0 m good dlow dtop unit scale route".split())
    P["zt"] = P.et / P.st
    v = V.reindex(P.nct)
    P["kind"] = v.kind.values
    P["bad"] = (
        (
            (v.dose_ok == False) | (v.fair == False) | ((v.benefit != True) & v.dose_ok.notna()) | v.kind.isin(["challenge", "antibody"])
        ).values
        | P.nct.isin(trial_readings.TROUBLE).values
        | (P.good == 0).values
    )
    return P[~P.bad]


def rate(P):
    P = P.sort_values("x").drop_duplicates("nct")
    w = P.w.values
    f = lambda v, j: np.average(v[j], weights=w[j])
    I = np.arange(len(P))
    J = rng.integers(0, len(P), (1500, len(P)))
    d = (P.pt - P.pl).values
    g = [f(d, j) for j in J]
    return f"placebo {100 * f(P.p0.values, I):5.2f}  this dose {100 * f(P.pl.values, I):5.2f}  approved {100 * f(P.pt.values, I):5.2f}  approved minus this {100 * f(d, I):5.2f} [{100 * np.percentile(g, 2.5):.2f}, {100 * np.percentile(g, 97.5):.2f}]  ({len(P)})"


if __name__ == "__main__":
    A = approved_doses()
    V = trial_readings.verdicts()
    R = pd.read_pickle(DERIVED / "effects.pkl")
    D = pd.read_pickle(DERIVED / "medicines.pkl").set_index("nct").drug
    print(len(A), "trials with an approved dose,", D.reindex(A.index).nunique(), "medicines")
    B = benefit(R, A, V)
    S = B[B.zt.abs() > 3.3]
    B.to_pickle(DERIVED / "approved_dose.pkl")
    print(
        "trials with the approved dose as a group and another dose:",
        B.nct.nunique(),
        "; approved dose clearly works:",
        S.nct.nunique(),
        "trials,",
        D.reindex(S.nct.unique()).nunique(),
        "medicines",
    )
    print(f"\nBENEFIT against the approved dose\n{'':22s}{'approved z > 3.3':30s}{'felt or event':30s}{'z > 5':30s}medicines")
    for lo, hi, n in BIN:
        d = S[(S.x >= lo) & (S.x < hi)]
        print(
            f"{n:22s}{share_kept.line(d):30s}{share_kept.line(d[d.kind.isin(['felt', 'event'])]):30s}{share_kept.line(d[d.zt.abs() > 5]):30s}{D.reindex(d.nct.unique()).nunique()}"
        )
    one = set(A.index[(A.usual / A.amount) > 0.99])
    U = B
    print(f"\n{'':22s}{'only one recommended dose':30s}{'a range of doses':30s}{'every trial, none chosen':30s}{'one trial per medicine'}")
    for lo, hi, n in BIN:
        q = lambda X: X[(X.x >= lo) & (X.x < hi)]
        d = q(S)
        w = d.assign(m=D.reindex(d.nct).values, p=d.zt.abs()).sort_values("p", ascending=False).drop_duplicates("m")
        print(
            f"{n:22s}{share_kept.line(d[d.nct.isin(one)]):30s}{share_kept.line(d[~d.nct.isin(one)]):30s}{share_kept.line(q(U)):30s}{share_kept.line(w)}"
        )
    E = pd.read_pickle(DERIVED / "adverse_events.pkl")
    T = pd.read_pickle(DERIVED / "trials.pkl").set_index("nct")
    ill = (T.cond + "|" + T.mesh + "|" + T.title).str.lower()
    SBS = share_kept.side_by_side()
    N = E[(E.ser == 0) & E.nct.isin(A.index) & E.nct.isin(SBS)]
    X = []
    for g, rx in side_effects.GROUPS.items():
        d = (
            N[N.term.str.contains(rx, regex=True)]
            .groupby(["nct", "dose"], as_index=False)
            .agg(e1=("e1", "max"), n1=("n1", "max"), e0=("e0", "max"), n0=("n0", "max"), unit=("unit", "first"), freq=("freq", "first"))
        )
        d = d[~d.nct.map(ill).str.contains(side_effects.SICK[g], regex=True)]
        X.append(side_effects_against_approved(d, A).assign(g=g))
    X = pd.concat(X)
    X.to_pickle(DERIVED / "approved_dose_side_effects.pkl")
    Q = pd.read_pickle(DERIVED / "harms.pkl")
    Q = Q[Q.nct.isin(SBS) & (Q.back != "unmatched") & (Q.n1 >= 10) & (Q.n0 >= 10) & (Q.e1 <= Q.n1) & (Q.e0 <= Q.n0)]
    print(f"\nSIDE EFFECTS against the approved dose\n{'':22s}{'twenty named':30s}{'anyone with an event':30s}")
    a = side_effects_against_approved(Q[Q.what == "any event"], A)
    for lo, hi, n in BIN:
        f = lambda P: share_kept.line(P[(P.x >= lo) & (P.x < hi)])
        print(f"{n:22s}{f(X):30s}{f(a):30s}")
    for w in ("stopped, any reason", "stopped, side effects", "stopped, no effect"):
        P = side_effects_against_approved(Q[Q.what == w], A)
        print("\n" + w.upper())
        for lo, hi, n in BIN:
            q = P[(P.x >= lo) & (P.x < hi)]
            if q.nct.nunique() >= 12:
                print(f"   {n:20s}{rate(q)}")
        q = P[P.x < 0.8]
        print(f"   {'any lower dose':20s}{rate(q)}")
