"""How much of the protection from deaths, infarctions, strokes, relapses, attacks and hospital stays does a lower dose keep?

Fewer events are better, so every trial counts and none is chosen by its result.

Reads   data/derived/effects.pkl and trials.pkl
Writes  data/derived/serious_outcomes.pkl
Paper   Main text, Half the dose, most of the benefit; Supplementary Methods 6; Supplementary Table 23
"""

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED
import share_kept
from serious_events import KIND, LEFT_OUT, events


def pairs(E, order=("PRIMARY", "SECONDARY", "OTHER_PRE_SPECIFIED")):
    L = []
    E = E.assign(t=E.type.map({k: i for i, k in enumerate(order)}).fillna(9))
    for (n, kind), D in E.groupby(["nct", "kind"]):
        for (t, k), d in D.sort_values(["t", "k"]).groupby(["t", "k"], sort=True):
            got = False
            for ro in ("reported", "groups"):
                q = d[d.route == ro].groupby("dose", as_index=False).first()
                if len(q) < 2:
                    continue
                T = q.iloc[-1]
                m = q.se.mean()
                [
                    L.append(
                        (
                            n,
                            kind,
                            x.dose / T.dose,
                            *share_kept.terms(-x.eff / m, -T.eff / m),
                            x.eff,
                            x.se,
                            T.eff,
                            T.se,
                            T.scale,
                            T.out,
                            x.arm,
                            T.arm,
                            T.type,
                        )
                    )
                    for x in q.iloc[:-1].itertuples()
                ]
                got = True
                break
            if got:
                break
    return pd.DataFrame(L, columns="nct kind x a b e se et st scale out low top type".split())


if __name__ == "__main__":
    E = events(pd.read_pickle(DERIVED / "effects.pkl"))
    P = pairs(E)
    P = P[[n not in LEFT_OUT.get(k, "") for n, k in zip(P.nct, P.kind)]]
    P.to_pickle(DERIVED / "serious_outcomes.pkl")
    print(P.nct.nunique(), "trials with a hard outcome at two or more doses")
    H = P[(P.x >= 0.42) & (P.x < 0.58)]
    print(f"{'':16s}trials   sum of the top dose in standard errors     half keeps              a quarter to a third     two thirds to 0.8")
    for k, _ in KIND + [("all", "")]:
        D = P if k == "all" else P[P.kind == k]
        if k == "all":
            D = D.sort_values("type").drop_duplicates(["nct", "x"])
        u = D.drop_duplicates("nct")
        f = lambda lo, hi: share_kept.line(D[(D.x >= lo) & (D.x < hi)], n=1000)
        print(f"{k:16s}{len(u):5d}   {u.b.sum() / np.sqrt(max(len(u), 1)):6.1f}      {f(0.42, 0.58):28s}{f(0.2, 0.42):28s}{f(0.58, 0.9)}")
    for ty in ("PRIMARY",):
        D = P[P.type == ty].drop_duplicates(["nct", "x"])
        print(
            "primary only  half:",
            share_kept.line(D[(D.x >= 0.42) & (D.x < 0.58)]),
            "  quarter to third:",
            share_kept.line(D[(D.x >= 0.2) & (D.x < 0.42)]),
            "  tenth to fifth",
            share_kept.line(D[(D.x >= 0.05) & (D.x < 0.2)]),
        )
    U = P[P.type == "PRIMARY"].sort_values("b", ascending=False).drop_duplicates("nct")
    print("\nlargest primary results")
    T = pd.read_pickle(DERIVED / "trials.pkl").set_index("nct")
    for r in U.head(24).itertuples():
        print(
            "  ", r.nct, r.kind, "|", r.low[:34], "|", r.top[:34], "| %s: %.3f +- %.3f, top %.3f +- %.3f" % (r.scale, r.e, r.se, r.et, r.st)
        )
