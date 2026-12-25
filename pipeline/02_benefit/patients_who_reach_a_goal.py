"""Of 100 patients, how many reach the goal of treatment on placebo, on half the approved dose and on the approved dose, and how many cases of
side effects come with each half of the dose?

All trials with both doses whose main outcome counts people, none chosen by its result.

Reads   data/derived/effects.pkl, approved_dose.pkl, approved_dose_side_effects.pkl and medicines.pkl
Writes  data/derived/goals_reached.pkl; results/of_100_patients.csv
Paper   Main text, Half the dose, most of the benefit; Fig. 1b; Supplementary Note 2; Supplementary Tables 19 and 28
"""

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, RESULTS

N = 6000

ROUND = [
    "NCT00246025",
    "NCT00622700",
    "NCT00898677",
    "NCT01211145",
]  # the record counts those with a thrombosis, a relapse or without relief: turned round

NOT = ["NCT01261325"]  # percent reduction of attacks, not a share of people


def goals():
    """one line for each trial: shares of people who reached the goal"""
    E = pd.read_pickle(DERIVED / "effects.pkl")
    e = (
        E[(E.type == "PRIMARY") & (E.route == "groups") & (E.scale == "risk difference")]
        .drop_duplicates(["nct", "out", "arm"])
        .set_index(["nct", "out", "arm"])
    )
    B = pd.read_pickle(DERIVED / "approved_dose.pkl")
    d = pd.read_pickle(DERIVED / "medicines.pkl").set_index("nct").drug
    L = []
    for q in B[(B.x >= 0.42) & (B.x < 0.6) & ~B.nct.isin(NOT)].drop_duplicates("nct").itertuples():
        if (q.nct, q.out, q.low) in e.index and (q.nct, q.out, q.ref) in e.index:
            a, b = e.loc[(q.nct, q.out, q.low)], e.loc[(q.nct, q.out, q.ref)]
            L.append((q.nct, d[q.nct], q.out, a.v0, a.v1, b.v1, a.n0, a.n1, b.n1, abs(q.zt)))
    P = pd.DataFrame(L, columns="nct drug out p0 ph pf n0 nh nf z".split())
    k = P.nct.isin(ROUND)
    P.loc[k, ["p0", "ph", "pf"]] = 1 - P.loc[k, ["p0", "ph", "pf"]]
    P["w"] = 1 / (1 / P.n0 + 1 / P.nh + 1 / P.nf)
    return P


def effects():
    """extra cases of the common side effects per person, all counted in a trial added up"""
    X = pd.read_pickle(DERIVED / "approved_dose_side_effects.pkl")
    X = X[(X.x >= 0.42) & (X.x < 0.6)]
    return (
        X.assign(ph=X.pl - X.p0, pf=X.pt - X.p0)
        .groupby("nct")
        .agg(p0=("p0", "sum"), ph=("ph", "sum"), pf=("pf", "sum"), w=("w", "max"))
        .reset_index()
    )


def mean(P, r, add=False):
    """per 100 people: placebo, half, full, first half of the dose, second half; with ranges from trials drawn again"""
    X = 100 * P[["p0", "ph", "pf"]].values
    w = P.w.values
    f = lambda i: (lambda m: np.array([*m, m[1] - (0 if add else m[0]), m[2] - m[1]]))((X[i] * w[i, None]).sum(0) / w[i].sum())
    b = np.array([f(j) for j in r.integers(0, len(P), (N, len(P)))])
    m = f(np.arange(len(P)))
    return m, np.percentile(b, [2.5, 97.5], axis=0), b


if __name__ == "__main__":
    r = np.random.default_rng(1)
    P = goals()
    P.to_pickle(DERIVED / "goals_reached.pkl")
    o = []
    g = (
        P.groupby("drug")[["p0", "ph", "pf", "w"]]
        .apply(lambda d: pd.Series(np.average(d[["p0", "ph", "pf"]], axis=0, weights=d.w), index=["p0", "ph", "pf"]))
        .reset_index()
        .assign(w=1.0, nct=lambda d: d.drug)
    )
    print(len(P), "trials,", P.drug.nunique(), "medicines,", int((P.n0 + P.nh + P.nf).sum()), "people")
    S = effects()
    for n, D, add in (
        ("goal, all trials", P, False),
        ("goal, each trial the same", P.assign(w=1.0), False),
        ("goal, approved dose clearly works", P[P.z > 3.3], False),
        ("goal, one value for each medicine", g, False),
        ("goal, without psoriasis", P[~P.out.str.contains("PASI|sPGA|Psoria", case=False)], False),
        ("side effects, all trials", S, True),
        ("side effects, the trials with a goal", S[S.nct.isin(P.nct)], True),
    ):
        m, q, b = mean(D, r, add)
        o.append(
            (
                n,
                len(D),
                *[v for i in range(5) for v in (m[i], q[0, i], q[1, i])],
                100 / m[3],
                *np.percentile(100 / b[:, 3], [2.5, 97.5]),
                100 / m[4],
                *np.percentile(100 / b[:, 4], [2.5, 97.5]),
            )
        )
        print(
            f"{n:38s}{len(D):4d} trials  placebo {m[0]:5.1f}  half {m[1]:5.1f}  full {m[2]:5.1f}; first half of the dose {m[3]:5.1f} [{q[0, 3]:.1f}, {q[1, 3]:.1f}], second half {m[4]:4.1f} [{q[0, 4]:.1f}, {q[1, 4]:.1f}]; people for one more: {100 / m[3]:.1f} and {100 / m[4]:.1f}"
        )
    pd.DataFrame(
        o,
        columns=["group", "trials"]
        + [a + b for a in ("placebo", "half", "full", "first", "second") for b in ("", "_lo", "_hi")]
        + ["need_first", "need_first_lo", "need_first_hi", "need_second", "need_second_lo", "need_second_hi"],
    ).to_csv(RESULTS / "of_100_patients.csv", index=False, float_format="%.4f")
