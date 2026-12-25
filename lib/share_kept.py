"""The measure behind nearly all results: the share of a dose's effect over placebo that a lower dose keeps.

Effects are counted in standard errors of their trial. The share is their sum over trials at the lower dose divided by the sum at
the reference dose (`share`). `terms` limits the weight of a single trial to 15 standard errors without changing its ratio.
Intervals come from drawing whole trials again, so that dose groups that share a placebo group stay together.
"""

import numpy as np
import pandas as pd

from paths import DERIVED

BINS = [
    (0.02, 0.075, "a twentieth"),
    (0.075, 0.15, "a tenth"),
    (0.15, 0.22, "a sixth"),
    (0.22, 0.29, "a quarter"),
    (0.29, 0.42, "a third"),
    (0.42, 0.58, "a half"),
    (0.58, 0.72, "two thirds"),
    (0.72, 0.9, "three quarters"),
]

LONG = r"(?i)extension|long[- ]term|expansion|escalat|roll-?over|follow-?up study|continued access"

# 122 trials have such words in the title and would otherwise be used; their descriptions were read one by one without their results: these 49 drew their own participants by lot to dose groups treated at the same time and stay in, the other 73 go on with people of an earlier trial or give one dose after another
OWN = "NCT00262600 NCT00320801 NCT00340834 NCT00364533 NCT00467870 NCT00561574 NCT00565812 NCT00594568 NCT00605280 NCT00662155 NCT00688688 NCT00783094 NCT00809354 NCT00819585 NCT00948766 NCT00994890 NCT01006616 NCT01044459 NCT01244815 NCT01278407 NCT01298700 NCT01350999 NCT01392326 NCT01519089 NCT01618695 NCT01622569 NCT01923181 NCT01927861 NCT02064439 NCT02260986 NCT02463071 NCT02528188 NCT02571049 NCT02589626 NCT02607865 NCT02683239 NCT02697916 NCT02725411 NCT02952820 NCT03098420 NCT03350815 NCT03428100 NCT03781414 NCT03861039 NCT03907072 NCT04003389 NCT04257929 NCT04525885 NCT05693935".split()

STEP = r"(?i)\b(?:cohort|panel|escalat|part|stage|group [a-z0-9]+:|dose level|sad|mad|phase 1)\b"


def side_by_side():
    """trials whose dose groups were treated at the same time: phase 2 to 4 (or no phase given), no cohorts, panels or parts, no extension studies"""
    T = pd.read_pickle(DERIVED / "trials.pkl")
    Q = pd.read_pickle(DERIVED / "harms.pkl")
    ok = T[
        (T.phase.str.contains("PHASE2|PHASE3|PHASE4|NA", regex=True) | (T.phase == ""))
        & (~T.title.str.contains(LONG, regex=True) | T.nct.isin(OWN))
    ].nct
    return set(ok) - set(Q[Q.arm.str.contains(STEP, regex=True)].nct)


def terms(a, b, cap=15.0):
    """effects of the lower and the reference dose in standard errors; a trial beyond the cap keeps its ratio and loses weight: both terms shrink by one factor"""
    f = np.minimum(1.0, cap / np.maximum(np.maximum(np.abs(a), np.abs(b)), 1e-12))
    return a * f, b * f


def comparisons(R, types=("PRIMARY",), route="best", clip=15.0):
    """one line per trial and lower dose, from the first usable outcome of the trial"""
    R = R[R.type.isin(types) & (R.back != "unmatched") & (R.dose > 0) & (R.se > 0)].copy()
    L = []
    for (n, k), D in R.groupby(["nct", "k"], sort=False):
        best = None
        for ro in ("reported", "groups") if route == "best" else (route,):
            d = D[D.route == ro].groupby("dose", as_index=False).first()  # equal daily amounts: the first group
            if len(d) >= 2 and d.dose.max() >= D.dose.max() * 0.999:
                best = d
                break
        if best is None:
            continue
        t = best.iloc[-1]
        m = best.se.mean()
        for q in best.iloc[:-1].itertuples():
            L.append(
                (
                    n,
                    k,
                    q.dose / t.dose,
                    q.eff,
                    q.se,
                    t.eff,
                    t.se,
                    m,
                    t.route,
                    t.scale,
                    q.arm,
                    t.arm,
                    t.out,
                    t.type,
                    t.dose,
                    q.dose,
                    t.unit,
                    t.how,
                    t.back,
                    t.flex,
                    t.freq,
                    q.n1,
                    t.n1,
                    t.n0,
                    len(best),
                    t.skel,
                )
            )
    P = pd.DataFrame(
        L, columns="nct k x e se et st m route scale low top out type dtop dlow unit how back flex freq n1 nt n0 ndose skel".split()
    )
    P["zt"] = P.et / P.st
    P["z"] = P.e / P.se
    g = np.sign(P.et)
    P["a"], P["b"] = terms(g * P.e / P.m, g * P.et / P.m, clip)
    return P


def first_outcome(P):
    """each trial with its first usable outcome only"""
    return P[P.k == P.groupby("nct").k.transform("min")]


def share(D, n=2000, seed=1, a="a", b="b"):
    """share kept, its 95 % interval and the number of trials"""
    G = D.groupby("nct")[[a, b]].sum().values
    f = G[:, 0].sum() / G[:, 1].sum()
    r = np.random.default_rng(seed).integers(0, len(G), (n, len(G)))
    B = G[r].sum(1)
    B = B[:, 0] / B[:, 1]
    return f, np.percentile(B, 2.5), np.percentile(B, 97.5), len(G)


def line(D, **k):
    """the same as text; a dash for fewer than eight trials"""
    return "   -" if D.nct.nunique() < 8 else "%.2f [%.2f, %.2f] %4d" % share(D, **k)


def cost_of_halving(X, rng, n=1000):
    """points of the full effect lost with each halving of the dose, with their interval"""
    l = np.log2(X.x.values)
    a, b = X.a.values, X.b.values
    f = lambda i: (b[i] * (b[i] - a[i]) * -l[i]).sum() / ((b[i] * l[i]) ** 2).sum()
    g = list(X.groupby("nct").indices.values())
    B = [f(np.concatenate([g[k] for k in rng.integers(0, len(g), len(g))])) for _ in range(n)]
    return 100 * f(np.arange(len(X))), *(100 * np.percentile(B, [2.5, 97.5])), len(g)
