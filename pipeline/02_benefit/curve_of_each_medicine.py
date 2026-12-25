"""How much does half, a quarter and twice the approved dose achieve for each single medicine?

Each medicine has its own saturation curve, estimated from its own trials and from the spread of curves among all medicines.

Reads   data/derived/approved_dose.pkl; lib/label_doses.py
Writes  results/medicines.csv and curve_of_all_medicines.txt (mean and logarithm of the spread of log k)
Paper   Main text, Why one number fits so many medicines; Figs. 3b and 6a; Supplementary Table 10
"""

import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, RESULTS
import approved
import dose_curves

if __name__ == "__main__":
    B = pd.read_pickle(DERIVED / "approved_dose.pkl")
    B = B[(B.zt.abs() > 3.3)]
    A = approved.approved_doses()
    B["drug"] = B.nct.map(A.drug)
    T = []
    for n, D in B.groupby("nct"):
        g = np.sign(D.et.iloc[0])
        x = np.append(D.x.values, 1.0)
        y = g * np.append(D.e.values, D.et.iloc[0])
        s = np.append(D.se.values, D.st.iloc[0])
        m = s.mean()
        V = np.minimum.outer(s, s) ** 2 * 0.5
        np.fill_diagonal(V, s**2)
        T.append((n, x, y / m, V / m**2, D.drug.iloc[0]))
    u = np.log(dose_curves.GRID)
    LL = np.array([[dose_curves.gls(x, y, V, dose_curves.saturation(x, k))[0] for k in dose_curves.GRID] for _, x, y, V, _ in T])
    dr = np.array([t[4] for t in T])
    names = sorted(set(dr))
    G = np.array([LL[dr == d].sum(0) for d in names])

    def nll(p):
        w = np.exp(-0.5 * ((u - p[0]) / np.exp(p[1])) ** 2)
        w /= w.sum()
        return -np.sum(np.log((np.exp(G - G.max(1, keepdims=True)) * w).sum(1)) + G.max(1))

    r = minimize(nll, [np.log(0.2), 0.3], method="Nelder-Mead")
    w = np.exp(-0.5 * ((u - r.x[0]) / np.exp(r.x[1])) ** 2)
    w /= w.sum()
    R = []
    np.savetxt(RESULTS / "curve_of_all_medicines.txt", r.x)
    f = lambda x, k: x * (1 + k) / (x + k)
    for d, l in zip(names, G):
        p = np.exp(l - l.max()) * w
        p /= p.sum()
        o = [d, int((dr == d).sum())]
        for x in (0.5, 0.25, 2.0):
            s = f(x, dose_curves.GRID)
            i = np.argsort(s)
            c = np.cumsum(p[i])
            o += [(p * s).sum(), s[i][np.searchsorted(c, 0.025)], s[i][np.searchsorted(c, 0.975)]]
        o.append(bool((B.x[B.drug == d] <= 0.62).any()))
        R.append(o)
    R = pd.DataFrame(
        R, columns="medicine trials half half_lo half_hi quarter quarter_lo quarter_hi double double_lo double_hi lower_dose_tested".split()
    ).sort_values("half")
    R.to_csv(RESULTS / "medicines.csv", index=False, float_format="%.3f")
    print(
        len(R),
        "medicines,",
        len(T),
        "trials; dose of half effect: middle %.2f of the approved dose, spread factor %.1f" % (np.exp(r.x[0]), np.exp(np.exp(r.x[1]))),
    )
    s = f(0.5, dose_curves.GRID)
    i = np.argsort(s)
    c = np.cumsum(w[i])
    print(
        "true share at half the approved dose, 10/25/50/75/90 % of medicines:",
        [round(float(s[i][np.searchsorted(c, q)]), 2) for q in (0.1, 0.25, 0.5, 0.75, 0.9)],
        "; over 0.9:",
        round(w[s > 0.9].sum(), 2),
        "; over 0.8:",
        round(w[s > 0.8].sum(), 2),
        "; under 0.6:",
        round(w[s < 0.6].sum(), 2),
    )
    print("mean over medicines: half %.2f, quarter %.2f, double %.2f" % tuple((w * f(x, dose_curves.GRID)).sum() for x in (0.5, 0.25, 2)))
    P = R[(R.half_hi - R.half_lo) < 0.25]
    print(len(P), "medicines known to better than +-0.125; a dose of 0.62 or less was tested in", int(P.lower_dose_tested.sum()))
    print("least left at a half:", [(a, round(b, 2)) for a, b in P[["medicine", "half"]].head(12).values.tolist()])
    print("most left at a half:", [(a, round(b, 2)) for a, b in P[["medicine", "half"]].tail(14).values.tolist()])
