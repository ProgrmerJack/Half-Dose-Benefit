"""Does the benefit of the lower dose fade? Outcomes that a trial reports at several times: the share kept at the first and at the last of them.

Only benefits up to the time of the main outcome. Safety, measures of something else than the illness, and results after a change of
treatment are left out by the words below; every outcome that is used was checked by its title, without its numbers.

Reads   data/raw/register/; data/derived/highest_dose.pkl and effects.pkl
Writes  data/derived/early_and_late.pkl; results/early_and_late.csv
Paper   Main text, Half the dose, most of the benefit and Where the rule stops; Supplementary Note 3; Supplementary Tables 11 and 29
"""

import gzip
import json
import pathlib
import re
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, REGISTER, RESULTS
import group_doses
import outcome_records
import share_kept
from outcome_records import weeks

num = outcome_records.num

TM = re.compile(r"(?:week|wk|day|month|year|hour|visit)s?\s*\d|\d\s*-?\s*(?:week|wk|day|month|year|hour|min)", re.I)

LAB = re.compile(
    r"baseline(?! to| at)|follow[- ]?up|post-?treat|post treat|off[- ]treat|washout|wash-out|withdraw|extension|open[- ]label|\bOL\b|screen|run-?in|week 0\b|day 0\b|re-?treat|after last|discontinu|years old|visual|first response",
    re.I,
)

OUTC = re.compile(
    r"extension|open-label|follow-up|withdrawal|baseline value|temperature|methotrexate \(mtx\) and|continuation|time to |sleep quality|resource|work productivity|potassium|heart rate|pulse|hematocrit|haematocrit|blood cell|platelet|hypotension|serial fev|electrolyte|sodium|calcium|creatinine(?! ratio)|egfr|ecg|adverse|safety|compliance",
    re.I,
)


def vals(o, c, a):
    pt = (o.get("paramType") or "").upper()
    un = (o.get("unitOfMeasure") or "").lower()
    dt = (o.get("dispersionType") or "").lower().replace("_", " ")
    den = {q["groupId"]: num(q["value"]) for d in o.get("denoms", [])[:1] for q in d.get("counts", [])}
    dn = {q["groupId"]: num(q["value"]) for d in c.get("denoms", [])[:1] for q in d.get("counts", [])}
    V = {}
    for m in a.get("measurements", []):
        v = num(m.get("value"))
        n = dn.get(m["groupId"]) or den.get(m["groupId"])
        s = num(m.get("spread"))
        lo, hi = num(m.get("lowerLimit")), num(m.get("upperLimit"))
        p = None
        if v is None or not n or n < 5:
            continue
        if pt == "COUNT_OF_PARTICIPANTS" or (
            pt == "NUMBER" and re.search(r"participant|patient|subject", un) and not re.search(r"percent|%", un)
        ):
            p = v / n
        elif (
            re.search(
                r"percent(?:age)? of (?:participant|patient|subject)|% of (?:participant|patient|subject)",
                un + " " + o.get("title", "").lower(),
            )
            and s is None
        ):
            p = v / 100
        if p is not None:
            if 0 <= p <= 1:
                V[m["groupId"]] = (p, np.sqrt(max(p * (1 - p), 0.25 / n) / n))
        elif s and "standard deviation" in dt:
            V[m["groupId"]] = (v, s / np.sqrt(n))
        elif s and "standard error" in dt:
            V[m["groupId"]] = (v, s)
        elif lo is not None and hi is not None and "95" in dt and hi > lo:
            V[m["groupId"]] = (v, (hi - lo) / 3.92)
    return V


def one(x):
    n = x["protocolSection"]["identificationModule"]["nctId"]
    L = []
    if n not in W:
        return L
    for k, o in enumerate(x["resultsSection"].get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])):
        t = o.get("title", "")
        if o.get("reportingStatus") not in (None, "POSTED") or outcome_records.SAFE.search(t) or OUTC.search(t):
            continue
        r, _ = group_doses.read_doses([(g["id"], g.get("title", ""), g.get("description", "")) for g in o.get("groups", [])])
        if r is None or r["back"] == "unmatched" or not r["P"]:
            continue
        for c in o.get("classes", []):
            for a in c.get("categories", []):
                lab = " ".join(((c.get("title") or "") + " | " + (a.get("title") or "")).split()).strip(" |")
                if not TM.search(lab) or LAB.search(lab):
                    continue
                w = weeks(lab)
                V = vals(o, c, a)
                if w == w and r["P"] in V and sum(i in V for i in r["D"]) >= 2:
                    L += [(n, k, o.get("type"), t[:160], lab[:60], w, r["D"][i], *V[i], *V[r["P"]]) for i in r["D"] if i in V]
    return L


def page(p):
    return [r for x in json.load(gzip.open(p, "rt")) for r in one(x)]


W = set(pd.read_pickle(DERIVED / "highest_dose.pkl").nct)


def benefits(X):
    """the illness itself, up to the time of the main outcome"""
    M = pd.read_pickle(DERIVED / "highest_dose.pkl").drop_duplicates("nct").set_index("nct")
    E = pd.read_pickle(DERIVED / "effects.pkl").drop_duplicates(["nct", "k"]).set_index(["nct", "k"]).frame
    mw = {n: weeks(str(E.get((n, k), ""))) for n, k in M.k.items()}
    o = X.out.str.lower()
    mo = X.nct.map(M.out).str.lower()
    no = o.str.contains(r"hemoglobin|haemoglobin") & ~o.str.contains(r"a1c|glyc") & ~mo.str.contains(r"hemoglobin(?! a1c)|anemi|anaemi")
    no |= o.str.contains("blood pressure") & ~mo.str.contains("blood pressure|sbp|dbp|hypert")
    no |= o.str.contains(r"body weight|in weight|weight \(kg\)|body mass|waist") & ~mo.str.contains("weight|bmi|body mass")
    return X[~no & (X.wk <= 1.1 * X.nct.map(mw) + 0.3)].sort_values(["nct", "type", "k", "wk", "dose"], kind="stable")


def build(X, lo=0.42, hi=0.58, late=6.0, gap=2.0, z=3.3):
    L = []
    for n, Z in X.groupby("nct", sort=False):
        for (ty, k), D in Z.groupby(["type", "k"], sort=False):
            D = D.drop_duplicates(["wk", "dose"])
            top = D.dose.max()
            ok = [w for w, d in D.groupby("wk") if top in d.dose.values and len(d) >= 2]
            if len(ok) < 2 or max(ok) < late or max(ok) - min(ok) < gap:
                continue
            r = []
            for w in (min(ok), max(ok)):
                d = D[D.wk == w].set_index("dose")
                h = [q for q in d.index if lo <= q / top < hi]
                if h:
                    a, b = d.loc[h[0]], d.loc[top]
                    r += [a.v1 - a.v0, np.hypot(a.s1, a.s0), b.v1 - b.v0, np.hypot(b.s1, b.s0)]
            if len(r) == 8 and abs(r[6] / r[7]) > z:
                L.append((n, k, D.out.iloc[0], min(ok), max(ok), *r))
                break
    return pd.DataFrame(L, columns="nct k out early late eh1 sh1 et1 st1 eh2 sh2 et2 st2".split())


def run(P, chosen=True, n=4000):
    m1 = (P.sh1 + P.st1) / 2
    m2 = (P.sh2 + P.st2) / 2
    g = np.sign(P.et2) if chosen else np.sign(P.eh1 / m1 + P.et1 / m1 + P.eh2 / m2 + P.et2 / m2)
    G = np.c_[(*share_kept.terms(g * P.eh1 / m1, g * P.et1 / m1), *share_kept.terms(g * P.eh2 / m2, g * P.et2 / m2))]
    f = lambda S: (S[..., 0] / S[..., 1], S[..., 2] / S[..., 3])
    u, v = f(G.sum(0))
    p, q = f(G[np.random.default_rng(2).integers(0, len(G), (n, len(G)))].sum(1))
    c = lambda z: tuple(np.percentile(z, [2.5, 97.5]))
    return u, *c(p), v, *c(q), v - u, *c(q - p), len(P), P.early.median(), P.late.median()


if __name__ == "__main__":
    with Pool(8) as p:
        X = pd.DataFrame(
            [r for L in p.imap(page, sorted(REGISTER.glob("p*.json.gz"))) for r in L],
            columns="nct k type out lab wk dose v1 s1 v0 s0".split(),
        )
    X = benefits(X)
    R = []
    for n, kw, ch in (
        ("full dose clearly works", {}, True),
        ("last time 24 weeks or later", dict(late=23.5, gap=8.0), True),
        ("a quarter to 0.42 of the dose", dict(lo=0.2, hi=0.42), True),
        ("none chosen", dict(z=0), False),
        ("none chosen, last time 24 weeks or later", dict(z=0, late=23.5, gap=8.0), False),
    ):
        P = build(X, **kw)
        r = run(P, ch)
        R.append((n, *r))
        print(
            f"{n:42s}early %.2f [%.2f, %.2f]  late %.2f [%.2f, %.2f]  late minus early %+.2f [%+.2f, %+.2f]  %d trials, week %.0f to %.0f"
            % r
        )
        if not kw:
            P.to_pickle(DERIVED / "early_and_late.pkl")
    pd.DataFrame(R, columns="group early e_lo e_hi late l_lo l_hi change c_lo c_hi trials week1 week2".split()).to_csv(
        RESULTS / "early_and_late.csv", index=False, float_format="%.4f"
    )
