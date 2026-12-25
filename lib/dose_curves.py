"""Saturation curves: the effect at a dose x, relative to the reference dose, is x(1 + k)/(x + k), with k the dose of half-maximal effect.

`gls` gives the likelihood of a shape for one trial, whose own size of effect is free, with the noise that its doses share through
the placebo group. `mixture` lets the logarithm of k vary between trials.
"""

import numpy as np
from scipy.optimize import minimize


def steps(P):
    """per trial: doses relative to the top, effects and variances; covariance of two arms through the placebo group approximated by half of the smaller variance"""
    o = []
    for n, D in P.groupby("nct"):
        g = np.sign(D.et.iloc[0])
        x = np.append(D.x.values, 1.0)
        y = g * np.append(D.e.values, D.et.iloc[0])
        s = np.append(D.se.values, D.st.iloc[0])
        m = s.mean()
        V = np.minimum.outer(s, s) ** 2 * 0.5
        np.fill_diagonal(V, s**2)
        o.append((n, x, y / m, V / m**2))
    return o


def gls(x, y, V, h):  # the trial's own size of effect is free: profile likelihood of the shape h
    W = np.linalg.inv(V)
    b = (h @ W @ y) / (h @ W @ h)
    r = y - b * h
    return -0.5 * (r @ W @ r), b


saturation = lambda x, k: x * (1 + k) / (x + k)

GRID = np.exp(np.linspace(np.log(1e-3), np.log(1e2), 61))


def mixture(T):
    """k = dose of half the maximal effect as a share of the top dose; log k normal(mu,sd) over trials"""
    L = np.array([[gls(x, y, V, saturation(x, k))[0] for k in GRID] for _, x, y, V in T])
    u = np.log(GRID)

    def nll(p):
        w = np.exp(-0.5 * ((u - p[0]) / np.exp(p[1])) ** 2)
        w /= w.sum()
        return -np.sum(np.log((np.exp(L - L.max(1, keepdims=True)) * w).sum(1)) + L.max(1))

    r = minimize(nll, [np.log(0.3), 0.3], method="Nelder-Mead")
    return r.x, -r.fun, L


def curve(p, x):
    """share kept at the doses x, averaged over the mixture p"""
    u = np.log(GRID)
    w = np.exp(-0.5 * ((u - p[0]) / np.exp(p[1])) ** 2)
    w /= w.sum()
    return np.array([(w * saturation(q, GRID)).sum() for q in np.atleast_1d(x)])
