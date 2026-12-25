"""The trials begun before a given year, and later trials of other medicines."""

import pandas as pd

from paths import DERIVED

YEAR = 2014

BINS = [
    (0.075, 0.15, "a tenth"),
    (0.15, 0.22, "a sixth"),
    (0.22, 0.29, "a quarter"),
    (0.29, 0.42, "a third"),
    (0.42, 0.58, "half"),
    (0.58, 0.72, "two thirds"),
]


def split(year=YEAR):
    """(trials begun before the year, trials begun since with medicines not among the first)"""
    M = pd.read_pickle(DERIVED / "highest_dose.pkl")
    T = pd.read_pickle(DERIVED / "trials.pkl").set_index("nct")
    G = pd.read_pickle(DERIVED / "medicines.pkl").set_index("nct")
    y = pd.to_numeric(M.nct.map(T.start).str[:4], errors="coerce")
    d = M.nct.map(G.drug).fillna("")
    M["drug"] = d.where(d != "", M.nct.map(G["first"]).fillna("")).str.lower()
    A = M[y < year]
    B = M[(y >= year) & ~(M.drug.isin(set(A.drug) - {""}))]
    return A, B
