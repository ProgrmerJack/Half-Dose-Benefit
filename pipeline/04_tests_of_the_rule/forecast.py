"""Does the rule foretell? What the trials begun before 2014 show at each dose is applied to trials of other medicines begun since.

Reads   data/derived/highest_dose.pkl, trials.pkl and medicines.pkl
Writes  data/derived/forecast.pkl; results/forecast.csv, forecast_single_trials.txt and forecast_place_on_curve.csv
Paper   Main text, Half the dose, most of the benefit; Fig. 1d; Supplementary Note 4; Supplementary Table 30
"""

import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, RESULTS
import dose_curves
import share_kept
from forecast_sets import BINS, YEAR, split


def table(A, B):
    return pd.DataFrame(
        [(n, *share_kept.share(A[(A.x >= lo) & (A.x < hi)]), *share_kept.share(B[(B.x >= lo) & (B.x < hi)])) for lo, hi, n in BINS],
        columns="dose early early_lo early_hi early_trials later later_lo later_hi later_trials".split(),
    )


def foretell(A, B, T, n=4000):
    """slope and correlation of the measured on the foretold effects of the single later trials, in standard errors"""
    mid = [np.log(np.sqrt(lo * hi)) for lo, hi, _ in BINS]
    q = B[(B.x >= BINS[0][0]) & (B.x < BINS[-1][1])]
    f = np.interp(np.log(q.x), mid, T.early)
    q = q.assign(p=q.b * f)
    g = q.assign(u=q.a * q.p, v=q.p**2).groupby("nct")[["u", "v"]].sum().values
    b = g[np.random.default_rng(1).integers(0, len(g), (n, len(g)))].sum(1)
    return g[:, 0].sum() / g[:, 1].sum(), *np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5]), np.corrcoef(q.a, q.p)[0, 1], len(g), len(q), q


def place(A, B, n=400):
    """highest dose as a multiple of the dose of half effect in the earlier and in the later trials, trials drawn again"""
    u = np.log(dose_curves.GRID)
    q = [
        np.array(
            [
                [dose_curves.gls(x, y, V, dose_curves.saturation(x, k))[0] for k in dose_curves.GRID]
                for _, x, y, V in dose_curves.steps(M[M.x >= 0.01])
            ]
        )
        for M in (A, B)
    ]

    def fit(Q, p):
        m = Q.max(1, keepdims=True)
        E = np.exp(Q - m)
        w = lambda p: (lambda v: v / v.sum())(np.exp(-0.5 * ((u - p[0]) / np.exp(p[1])) ** 2))
        return minimize(
            lambda p: -np.log((E * w(p)).sum(1) + 1e-300).sum(), p, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-3)
        ).x

    f = [fit(Q, (np.log(0.18), np.log(np.log(5.0)))) for Q in q]
    r = np.random.default_rng(1)
    R = np.array([[fit(Q[r.integers(0, len(Q), len(Q))], p)[0] for Q, p in zip(q, f)] for _ in range(n)])
    c = lambda v: np.percentile(np.exp(v), [2.5, 97.5])
    return pd.DataFrame(
        [
            ("begun before 2014", np.exp(-f[0][0]), *c(-R[:, 0])),
            ("later", np.exp(-f[1][0]), *c(-R[:, 1])),
            ("later over earlier", np.exp(f[0][0] - f[1][0]), *c(R[:, 0] - R[:, 1])),
        ],
        columns="trials times lo hi".split(),
    )


if __name__ == "__main__":
    A, B = split()
    T = table(A, B)
    T.to_csv(RESULTS / "forecast.csv", index=False, float_format="%.4f")
    print(
        f"trials begun before {YEAR}: {A.nct.nunique()}; later trials of other medicines: {B.nct.nunique()}, medicines {B.drug[B.drug != ''].nunique()}"
    )
    print(T.round(3).to_string(index=False))
    s = foretell(A, B, T)
    print("measured against foretold effect of single trials: slope %.3f [%.3f, %.3f], correlation %.2f, %d trials, %d dose steps" % s[:6])
    s[6][["nct", "x", "a", "p"]].to_pickle(DERIVED / "forecast.pkl")
    np.savetxt(RESULTS / "forecast_single_trials.txt", np.array(s[:6]))
    from scipy.stats import chi2

    z = (T.later - T.early) / np.hypot((T.early_hi - T.early_lo) / 3.92, (T.later_hi - T.later_lo) / 3.92)
    q = (z**2).sum()
    pl = place(A, B)
    pl.loc[len(pl)] = ("chi-square of the six misses, p", q, chi2.sf(q, len(z)), np.nan)
    pl.to_csv(RESULTS / "forecast_place_on_curve.csv", index=False, float_format="%.4f")
    print("misses in standard errors:", dict(zip(T.dose, z.round(1))))
    print(pl.round(3).to_string(index=False))
    m = dose_curves.mixture(dose_curves.steps(A[A.x >= 0.01]))[0]
    print(
        "saturation curves fixed on the earlier trials give at",
        [n for *_, n in BINS],
        np.round([dose_curves.curve(m, B[(B.x >= lo) & (B.x < hi)].x.values).mean() for lo, hi, _ in BINS], 3),
    )
    for y in (2010, 2012, 2016):
        a, b = split(y)
        t = table(a, b).set_index("dose").loc["half"]
        print(
            f"split at {y}: half foretold {t.early:.3f}, measured {t.later:.3f} [{t.later_lo:.3f}, {t.later_hi:.3f}], {int(t.later_trials)} trials"
        )
