"""Which doses do people in the United States take, and what does a tablet of half the strength cost?

Reads   data/raw/household_survey/h254adta.zip (see pipeline/00_fetch_inputs/household_survey.py); data/raw/labels/
Writes  results/doses_people_take.csv, doses_people_take_by_medicine.csv, prices.csv and price_pairs.csv
Paper   Abstract; Main text, Doses in use and limited supplies; Fig. 6c; Extended Data Table 7; Supplementary Note 12; Supplementary
        Tables 3, 25 and 39
"""

import gzip
import io
import json
import pathlib
import re
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import LABELS, RESULTS, SURVEY
from survey_doses import TOP, WORDS, design, doses, load, number, ratio


def price(n=4000, least=20):
    """what a tablet or capsule of half the strength costs, relative to one of the full strength of the same product: all payments together, median price of pairs of strengths that differ by a factor of about two, each bought 20 times or more in the sample"""
    z = zipfile.ZipFile(SURVEY)
    D = pd.read_stata(
        io.BytesIO(z.open("h254a.dta").read()),
        convert_categoricals=False,
        columns="RXNAME RXDRGNAM RXQUANTY RXFORM RXSTRENG RXSTRUNT RXXP24X".split(),
    )
    D["g"] = D.RXDRGNAM.str.strip().str.lower()
    q = D[D.g.isin(TOP) & D.RXFORM.str.contains("TAB|CAP|TB|CP", na=False) & ~D.RXFORM.str.contains("TBPK", na=False)].copy()
    q["s"] = pd.to_numeric(q.RXSTRENG, errors="coerce") * q.RXSTRUNT.map({"MG": 1.0, "MCG": 1e-3})
    q = q[(q.s > 0) & (q.RXQUANTY > 0) & (q.RXXP24X > 0)]
    q["u"] = q.RXXP24X / q.RXQUANTY
    q["name"] = q.RXNAME.str.strip().str.upper().str.split().str[0]
    o = []
    for (m, b), G in q.groupby(["g", "name"]):
        c = G.groupby("s").u.agg(["size", "median"])
        c = c[c["size"] >= least]
        o += [
            (m, b, s, t, int(c["size"][s]), int(c["size"][t]), c["median"][s], c["median"][t], c["median"][s] / c["median"][t])
            for s in c.index
            for t in c.index
            if 1.8 <= t / s <= 2.2
        ]
    P = pd.DataFrame(o, columns="medicine product half_strength strength bought_half bought price_half price ratio".split())
    v = np.log(P.ratio).groupby(P.medicine).mean()
    r = np.random.default_rng(1)
    b = [v.values[r.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return P, (np.exp(v.mean()), *np.exp(np.percentile(b, [2.5, 97.5])), np.exp(v.median()), len(v), len(P))


def check():
    """is each highest dose in the text of a label in hand?"""
    bad = []
    for m, t in TOP.items():
        f = LABELS / f"{m}.json.gz"
        q = json.load(gzip.open(f, "rt")) if f.exists() else []
        s = " ".join(" ".join(str(z.get("dosage_and_administration")).split()) for z in q)
        if not re.search(WORDS.get(m, rf"(?<![\d.]){t:g}\s*mg"), s, re.I):
            bad.append(m)
    return bad


if __name__ == "__main__":
    D = load()
    P = design(D)
    U = doses(D)
    K = U[U.x.notna()]
    print("highest dose not found in a label in hand:", check() or "none")
    print(
        "people in the sample taking one of the",
        U.m.nunique(),
        "medicines:",
        U.id.nunique(),
        "; millions %.1f [%.1f, %.1f]" % number(U.id, P),
    )
    print("person-medicines", len(U), "; dose known", len(K), f"= {len(K) / len(U):.3f}")
    CL = (
        ("highest dose or more", K.x >= 1 / 1.26),
        ("between half and highest", (K.x >= 0.6) & (K.x < 1 / 1.26)),
        ("about half", (K.x >= 0.42) & (K.x < 0.6)),
        ("less than half", K.x < 0.42),
        ("half or less", K.x < 0.6),
    )
    R = []
    for n, y in CL:
        r = ratio(K, y, P)
        N = number(K[y].id, P)
        R.append((n, *r, *N, int(y.sum())))
        print(f"   {n:26s}{r[0]:.3f} [{r[1]:.3f}, {r[2]:.3f}] of all courses; people, millions {N[0]:.1f} [{N[1]:.1f}, {N[2]:.1f}]")
    r = np.random.default_rng(1)
    F = []  # unknown doses drawn from the known ones of the same medicine
    for _ in range(100):
        V = U.copy()
        for m, g in U.groupby("m"):
            k, i = g[g.x.notna()], g.index[g.x.isna()]
            if len(i):
                V.loc[i, "x"] = r.choice(k.x.values, len(i), p=(k.w / k.w.sum()).values)
        F.append((number(V[V.x >= 1 / 1.26].id, P)[0], number(V[V.x < 0.6].id, P)[0]))
    F = np.array(F).mean(0)
    print("with the unknown doses spread like the known ones: highest %.1f million, half or less %.1f million" % tuple(F))
    R += [
        ("highest dose, unknown filled in", np.nan, np.nan, np.nan, F[0], F[0] * R[0][5] / R[0][4], F[0] * R[0][6] / R[0][4], 0),
        ("half or less, unknown filled in", np.nan, np.nan, np.nan, F[1], F[1] * R[4][5] / R[4][4], F[1] * R[4][6] / R[4][4], 0),
    ]
    pd.DataFrame(R, columns="group share lo hi millions m_lo m_hi sample".split()).to_csv(
        RESULTS / "doses_people_take.csv", index=False, float_format="%.4f"
    )
    o = []
    for m, G in K.groupby("m"):
        a = number(U[U.m == m].id, P)
        o.append((m, U[U.m == m].id.nunique(), a[0], *(ratio(G, G.x >= 1 / 1.26, P)), *(ratio(G, G.x < 0.6, P))))
    T = pd.DataFrame(o, columns="medicine sample millions top top_lo top_hi half half_lo half_hi".split()).sort_values(
        "millions", ascending=False
    )
    T.to_csv(RESULTS / "doses_people_take_by_medicine.csv", index=False, float_format="%.4f")
    print(T.round(2).to_string(index=False))
    print("share on the highest dose, one count for each medicine: %.3f" % T.top.mean())
    P2, z = price()
    P2.to_csv(RESULTS / "price_pairs.csv", index=False, float_format="%.4f")
    pd.DataFrame([z], columns="ratio lo hi middle medicines pairs".split()).to_csv(RESULTS / "prices.csv", index=False, float_format="%.4f")
    print(
        "price of a tablet of half the strength, full strength = 1: %.2f [%.2f, %.2f], median %.2f, %d medicines, %d pairs of strengths" % z
    )
    d = P2[P2.price > 3]
    print("   the same for tablets that cost over 3 dollars: %.2f, %d pairs" % (np.exp(np.log(d.ratio).mean()), len(d)))
