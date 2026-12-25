"""How much of the benefit of the highest dose tested does a lower dose keep?

Uses the trials whose highest dose clearly works (3.3 standard errors) and that were read one by one: trials with a misread dose, with
groups that differ in more than the dose, in healthy volunteers, on antibody responses to vaccines, or with an outcome that is not a
benefit are left out. Also by kind of outcome, and what each halving of the dose costs.

Reads   data/derived/comparisons.pkl; data/readings/read_*.jsonl
Writes  data/derived/highest_dose.pkl, the main set of trials for the highest dose tested
Paper   Main text, Half the dose, most of the benefit; Extended Data Table 2; Supplementary Tables 5 and 6
"""

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED
import share_kept
from share_kept import cost_of_halving
from trial_readings import clean, verdicts

rng = np.random.default_rng(4)


if __name__ == "__main__":
    P = pd.read_pickle(DERIVED / "comparisons.pkl")
    V = verdicts()
    S = clean(P, V)
    u = S.drop_duplicates("nct")
    print(len(u), "trials read; verdict there for", u.kind.notna().sum())
    print(
        "dose wrong",
        (~u.ok).sum(),
        "; unfair",
        (~u.fair).sum(),
        "; not a benefit, direction or numbers doubtful",
        (~u.good).sum(),
        "; kinds",
        u.kind.value_counts().to_dict(),
    )
    M = S[S.ok & S.fair & S.good & S.kind.isin(["felt", "event", "measured"])]
    M.to_pickle(DERIVED / "highest_dose.pkl")
    print("main set:", M.nct.nunique(), "trials,", len(M), "dose steps")
    print(f"{'':16s}{'all':28s}{'what patients feel':28s}{'measured':28s}{'before reading':28s}middle half of trials")
    for lo, hi, n in share_kept.BINS:
        D = M[(M.x >= lo) & (M.x < hi)]
        F = S[(S.x >= lo) & (S.x < hi)]
        r = D.e / D.et
        print(
            f"{n:16s}{share_kept.line(D):28s}{share_kept.line(D[D.kind.isin(['felt', 'event'])]):28s}{share_kept.line(D[D.kind == 'measured']):28s}{share_kept.line(F):28s}{r.quantile(0.25):.2f} to {r.quantile(0.75):.2f}"
        )
    for n, D in (("all", M), ("felt or event", M[M.kind.isin(["felt", "event"])]), ("measured", M[M.kind == "measured"])):
        D = D[(D.x >= 0.04) & (D.x < 0.9)]
        print(f"{n}: each halving costs %.1f points [%.1f, %.1f] ({D.nct.nunique()} trials)" % cost_of_halving(D, rng)[:3])
    for k in ("challenge", "antibody"):
        D = S[S.ok & S.fair & (S.kind == k)]
        print(
            k,
            "half:",
            share_kept.line(D[(D.x >= 0.42) & (D.x < 0.58)]),
            "  quarter to third:",
            share_kept.line(D[(D.x >= 0.2) & (D.x < 0.42)]),
            "  up to a fifth:",
            share_kept.line(D[D.x < 0.2]),
        )
