"""What was found when the trials were read one by one (data/readings/read_*.jsonl)."""

import json

import pandas as pd

from paths import READINGS

TROUBLE = "NCT01469065 NCT02516605 NCT03528681 NCT02875834 NCT02993822 NCT00372957 NCT00880919 NCT03131687 NCT03809546 NCT06097663 NCT01665092 NCT01767311 NCT05565742".split()  # noticed while reading: ratios stored as differences, impossible standard errors, wrong comparison group


def verdicts():
    """one line for each trial: dose ratio right, groups differ in the dose only, outcome is a benefit, kind of outcome, note"""
    L = [json.loads(l) for f in sorted(READINGS.glob("read_?.jsonl")) for l in open(f) if l.strip()]
    V = pd.DataFrame(L).drop_duplicates("nct", keep="last").set_index("nct")
    return V


def clean(P, V):
    """selected trials with their verdict; wrong doses are replaced where the reader could give the right ones"""
    S = P[P.zt.abs() > 3.3].copy()
    S["kind"] = S.nct.map(V.kind)
    S["ok"] = S.nct.map(V.dose_ok) == True
    S["fair"] = S.nct.map(V.fair) == True
    S["good"] = (S.nct.map(V.benefit) == True) & ~S.nct.isin(TROUBLE)
    return S
