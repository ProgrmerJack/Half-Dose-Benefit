"""In the very same trials, does half the dose keep more of the benefit than of the side effects, and who stays in the trial?

Reads   data/derived/highest_dose.pkl, side_effects.pkl and harms.pkl
Writes  nothing; prints both shares, and people who left the trial by reason
Paper   Main text, Side effects fall faster
"""

import functools
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED
import share_kept
import side_effects

rng = np.random.default_rng(6)


@functools.cache
def extra(what):
    """extra people over placebo with this event, one line per trial and lower dose"""
    return side_effects.against_highest_dose(pd.read_pickle(DERIVED / "harms.pkl"), what)


def stay(lo, hi, ids=None, what="stopped, any reason"):
    """people who left, in percent: placebo, lower dose, top dose; trials weighted by their people; top minus lower with its range"""
    P = extra(what)
    P = P[(P.x >= lo) & (P.x < hi)].drop_duplicates("nct")
    P = P[P.nct.isin(ids)] if ids is not None else P
    P = P[(P.n0 >= 10) & (P.nl >= 10) & (P.nt >= 10)]
    if len(P) < 8:
        return "-"
    w = (1 / (1 / P.n0 + 1 / P.nl + 1 / P.nt)).values
    p0, pl, pt = (P.e0 / P.n0).values, (P.el / P.nl).values, (P.et / P.nt).values
    f = lambda v, j: np.average(v[j], weights=w[j])
    I = np.arange(len(P))
    J = rng.integers(0, len(P), (2000, len(P)))
    d = [f(pt - pl, j) for j in J]
    g = [f(p0 - pl, j) for j in J]
    return f"{len(P):5d} trials: placebo {100 * f(p0, I):5.2f}  lower {100 * f(pl, I):5.2f}  top {100 * f(pt, I):5.2f}   top minus lower {100 * f(pt - pl, I):5.2f} [{100 * np.percentile(d, 2.5):.2f}, {100 * np.percentile(d, 97.5):.2f}]   placebo minus lower {100 * f(p0 - pl, I):5.2f} [{100 * np.percentile(g, 2.5):.2f}, {100 * np.percentile(g, 97.5):.2f}]"


if __name__ == "__main__":
    M = pd.read_pickle(DERIVED / "highest_dose.pkl")
    S = pd.read_pickle(DERIVED / "side_effects.pkl")
    ids = set(M.nct) & set(S.nct)
    print(len(ids), "trials with proven benefit and side effects by name")
    A = extra("any event")
    W = extra("stopped, side effects")
    print(f"{'':16s}{'benefit':28s}{'twenty side effects':28s}{'anyone with an event':28s}quitting for side effects")
    for lo, hi, n in share_kept.BINS:
        b = lambda D: D[(D.x >= lo) & (D.x < hi) & D.nct.isin(ids)]
        print(f"{n:16s}{share_kept.line(b(M)):28s}{share_kept.line(b(S)):28s}{share_kept.line(b(A)):28s}{share_kept.line(b(W))}")
    for what in ("stopped, any reason", "stopped, side effects", "stopped, no effect"):
        print("\n" + what)
        [print(f"   {n:16s}", stay(lo, hi, what=what)) for lo, hi, n in share_kept.BINS]
    print("\nin the trials with proven benefit, any reason")
    [print(f"   {n:16s}", stay(lo, hi, ids=set(M.nct))) for lo, hi, n in share_kept.BINS]
    P = extra("stopped, any reason")
    P = P[P.x < 0.9]
    w = (1 / (1 / P.n0 + 1 / P.nl + 1 / P.nt) / P.groupby("nct").x.transform("size")).values
    ix = list(P.groupby("nct").indices.values())
    J = rng.integers(0, len(ix), (3000, len(ix)))

    def total(v):
        v = v.values
        s = np.array([[(v[i] * w[i]).sum(), w[i].sum()] for i in ix])
        b = s[J].sum(1)
        b = 100 * b[:, 0] / b[:, 1]
        return "%.2f [%.2f, %.2f]" % (100 * np.average(v, weights=w), *np.percentile(b, [2.5, 97.5]))

    print(
        "\nall lower doses together:",
        len(ix),
        "trials,",
        int(P.drop_duplicates("nct")[["nt", "n0"]].sum().sum() + P.nl.sum()),
        "people; quitting for any reason, points: top minus lower",
        total(P.et / P.nt - P.el / P.nl),
        "; placebo minus lower",
        total(P.e0 / P.n0 - P.el / P.nl),
        "; placebo minus top",
        total(P.e0 / P.n0 - P.et / P.nt),
    )
