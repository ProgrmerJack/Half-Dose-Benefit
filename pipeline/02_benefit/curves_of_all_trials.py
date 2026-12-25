"""What kind of curve is it? One common curve for all medicines (a straight line in the logarithm of the dose, a saturation curve, a power), or
a mixture in which every trial has its own saturation curve?

Reads   data/derived/comparisons.pkl
Writes  nothing; prints the likelihoods
Paper   Methods, Curves of single medicines
"""

import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED
from dose_curves import GRID, curve, gls, mixture, saturation, steps


def common(T, f, p0):
    g = lambda p: -sum(gls(x, y, V, f(x, p))[0] for _, x, y, V in T)
    r = minimize(g, p0, method="Nelder-Mead")
    return r.x, -r.fun


if __name__ == "__main__":
    P = pd.read_pickle(DERIVED / "comparisons.pkl")
    S = P[(P.zt.abs() > 3.3) & (P.x >= 0.01)]
    T = steps(S)
    print(len(T), "trials,", len(S), "steps")
    a = common(T, lambda x, p: np.maximum(1 + p[0] * np.log2(x), 0.02), [0.14])
    b = common(T, lambda x, p: saturation(x, np.exp(p[0])), [np.log(0.3)])
    c = common(T, lambda x, p: x ** p[0], [0.25])
    m = mixture(T)
    print(
        f"one line in the logarithm: {100 * a[0][0]:.1f} points per halving, log likelihood {a[1]:.1f}\none saturation curve: half effect at {np.exp(b[0][0]):.2f} of the top dose, {b[1]:.1f}\none power: x^{c[0][0]:.3f}, {c[1]:.1f}\nmixture of saturation curves: middle {np.exp(m[0][0]):.2f}, spread factor {np.exp(np.exp(m[0][1])):.1f}, {m[1]:.1f}"
    )
    X = [0.05, 0.1, 0.17, 0.25, 0.33, 0.5, 0.67, 0.8]
    print("share of dose      ", X)
    print("mixture predicts   ", np.round(curve(m[0], X), 2))
    print("logarithm predicts ", np.round(1 + a[0][0] * np.log2(X), 2))
    u = np.log(GRID)
    w = np.exp(-0.5 * ((u - m[0][0]) / np.exp(m[0][1])) ** 2)
    w /= w.sum()
    print(
        "trials whose top dose is over 3 times / 10 times the dose of half effect: %.0f %%, %.0f %%"
        % (100 * w[GRID < 1 / 3].sum(), 100 * w[GRID < 0.1].sum())
    )
