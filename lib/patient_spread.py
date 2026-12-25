"""Outcomes given as means with standard deviations: which of them are used, and the first of each trial."""

first_outcome = lambda P: P[P.k == P.groupby("nct").k.transform("min")]


def usable(P, plausible=3):
    q = P[["sh", "s1", "s0"]]
    return P[(q.max(axis=1) / q.min(axis=1) < plausible) & (P.z > 3.3) & (P.x >= 0.02) & (P.x < 0.9)]
