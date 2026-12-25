"""Lower against higher dose of the same medicine, with or without a placebo group: reading the doses, and pooled risk ratios."""

import re

import numpy as np
import pandas as pd

from paths import DERIVED
import share_kept
import group_doses


def read_doses_with_or_without_placebo(G):
    """like read_doses; a trial without placebo gets an empty placebo group, so that only its doses are read"""
    r, _ = group_doses.read_doses(G)
    if r is None and not any(group_doses.PLA.search(group_doses.norm(t)) for _, t, _ in G):
        r, _ = group_doses.read_doses(G + [("none", "Placebo", "")])  # no placebo in the trial: only the doses are read
    return r


LEFT_OUT = ["NCT00620542", "NCT01777568"]  # read one by one: a run-in period; oxygen in the breathing gas

STEPWISE = re.compile(r"\b(?:cohort|panel|escalat|part|stage|group [a-z0-9]+:|dose level|sad|mad|phase 1)\b", re.I)


def risk_ratio(P, rng, k=2000):
    """Risk on the lower dose against the higher dose (Mantel and Haenszel); several lower doses of a trial share the weight of its
    highest dose. Returns ratio, interval, trials, events and people, or None with fewer than eight trials."""
    if P.nct.nunique() < 8:
        return None
    m = P.groupby("nct").x.transform("size")
    N = P.nl + P.nt
    a = (P.el * P.nt / N / m).values
    b = (P.et * P.nl / N / m).values
    G = pd.DataFrame(dict(n=P.nct.values, a=a, b=b)).groupby("n")[["a", "b"]].sum().values
    f = G.sum(0)
    B = G[rng.integers(0, len(G), (k, len(G)))].sum(1)
    q = np.percentile(B[:, 0] / B[:, 1], [2.5, 97.5])
    u = P.drop_duplicates("nct")
    return f[0] / f[1], q[0], q[1], len(G), int(P.el.sum() + u.et.sum()), int(P.nl.sum() + u.nt.sum())


def as_text(r):
    return "-" if r is None else f"{r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}]  {r[3]} trials, {r[4]} events, {r[5]} people"


def titles_that_were_read():
    """trials that would be used but for words such as extension or long-term in their title: their descriptions were read one by one, and
    share_kept.OWN holds those that drew their own participants by lot to doses given at the same time"""
    phases = "PHASE2|PHASE3|PHASE4|^$|NA"
    E, I = pd.read_pickle(DERIVED / "direct_comparison.pkl"), pd.read_pickle(DERIVED / "direct_comparison_trials.pkl")
    Q, T = pd.read_pickle(DERIVED / "harms.pkl"), pd.read_pickle(DERIVED / "trials.pkl").set_index("nct")
    a = {n for n in E.nct.unique() if re.search(share_kept.LONG, I.title[n]) and re.search(phases, I.phase[n])}
    b = {n for n in set(Q.nct) if re.search(share_kept.LONG, T.title[n]) and re.search(phases, T.phase[n])}
    a -= set(E[E.arm.str.contains(STEPWISE)].nct) | set(LEFT_OUT)
    b -= set(Q[Q.arm.str.contains(share_kept.STEP, regex=True)].nct)
    assert set(share_kept.OWN) <= a | b
    return a | b
