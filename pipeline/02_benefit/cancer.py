"""Cancer: how many responses, how much time without progression and how much survival on a lower against a higher dose?

Placebo groups are rare in cancer and tumours seldom shrink untreated, so the two doses are compared directly. Every trial was read one
by one; the numbers come from the register.

Reads   data/raw/register/ and register_noplacebo/; data/readings/cancer.jsonl and cancer_time.jsonl
Writes  data/derived/cancer_responses.pkl and cancer_times.pkl; results/cancer_responses.csv and cancer_times.csv
Paper   Main text, One pattern, with a limit in cancer; Figs. 3a and 4d; Extended Data Table 4; Supplementary Note 7; Supplementary
        Tables 12 to 15 and 32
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
from paths import DERIVED, READINGS, REGISTER, REGISTER_NO_PLACEBO, RESULTS
import direct_comparison
import outcome_records
from direct_comparison import as_text, risk_ratio

num = outcome_records.num

V = {v["nct"]: v for v in map(json.loads, open(READINGS / "cancer.jsonl"))}


def one(x):
    n = x["protocolSection"]["identificationModule"]["nctId"]
    v = V.get(n)
    if not v or not v["use"]:
        return []
    o = x["resultsSection"]["outcomeMeasuresModule"]["outcomeMeasures"][v["k"]]
    un = (o.get("unitOfMeasure") or "").lower()
    pct = re.search(r"percent|%", un)
    prop = re.search(r"proportion", un)
    r = direct_comparison.read_doses_with_or_without_placebo([(g["id"], g.get("title", ""), g.get("description", "")) for g in o["groups"]])
    T = {g["id"]: g.get("title", "") for g in o["groups"]}
    den = {c["groupId"]: num(c["value"]) for d in o.get("denoms", [])[:1] for c in d.get("counts", [])}
    E = {}
    N = {}
    ok = lambda l: not v["cls"] or any(l == c or (c.endswith("*") and l.startswith(c[:-1])) for c in v["cls"])
    for c in o.get("classes", []):
        dn = {q["groupId"]: num(q["value"]) for d in c.get("denoms", [])[:1] for q in d.get("counts", [])}
        for a in c.get("categories", []):
            if not ok(" ".join(((c.get("title") or "") + " " + (a.get("title") or "")).split())):
                continue
            for m in a.get("measurements", []):
                g = m["groupId"]
                q = num(m.get("value"))
                k = dn.get(g) or den.get(g)
                if q is not None and k:
                    E[g] = E.get(g, 0) + (q / 100 * k if pct else (q * k if prop else q))
                    N[g] = k
    L = []
    for i, d in r["D"].items():
        if i in E and N[i] >= 10 and not any(s in T[i] for s in v["drop"]):
            for s, w in v["dose"].items():
                d = w if s in T[i] else d
            L.append((n, d, E[i], N[i], T[i][:70], v["kind"], o.get("title", "")[:150]))
    return L


def page(p):
    return [r for x in json.load(gzip.open(p, "rt")) for r in one(x)]


def pairs(E):
    L = []
    for n, G in E.groupby("nct"):
        d = G.groupby("dose", as_index=False).agg(
            e=("e", "sum"), n=("n", "sum"), arm=("arm", " + ".join), kind=("kind", "first"), out=("out", "first")
        )  # groups with the same amount per day are taken together
        if len(d) < 2:
            continue
        t = d.iloc[-1]
        L += [
            (n, r.dose / t.dose, r.e, r.n, t.e, t.n, r.arm, t.arm, t.kind, t.out)
            for r in d.iloc[:-1].itertuples()
            if 1 / 3 <= r.n / t.n <= 3 and r.dose / t.dose < 0.9
        ]
    return pd.DataFrame(L, columns="nct x el nl et nt low top kind out".split())


# ---------- time without progression and survival: medians by dose in the trials kept above and in 43 more, read one by one (data/derived/reading/cancer_time.jsonl)
VT = {v["nct"]: v for v in map(json.loads, open(READINGS / "cancer_time.jsonl"))}

KIND = {n: v["kind"] for q in (V, VT) for n, v in q.items() if v["use"]}

PFS = re.compile(
    r"progression[- ]?free|\bPFS\b|time to (?:tumou?r |disease )?progression|\bTTP\b|event[- ]free|disease[- ]free|relapse[- ]free|recurrence[- ]free",
    re.I,
)

SURV = re.compile(r"overall survival|\bOS\b|^survival|time to death|survival time", re.I)

NOT = re.compile(
    r"rate|probab|percent|at \d+ (?:month|year)|\d+-(?:month|year|week)|landmark|duration of (?:response|stable)|PFS2|second|crossover|after cross|phase 1b?\b|phase i\b|dose escalation|skeletal",
    re.I,
)


def times(x):
    """median time by dose: first outcome on progression, first on survival"""
    n = x["protocolSection"]["identificationModule"]["nctId"]
    L = []
    if n not in KIND:
        return L
    v = V.get(n, {})
    done = set()
    for o in x["resultsSection"].get("outcomeMeasuresModule", {}).get("outcomeMeasures", []):
        t = o.get("title", "")
        w = "survival" if SURV.search(t) and not PFS.search(t) else "progression" if PFS.search(t) else ""
        if (
            not w
            or w in done
            or NOT.search(t)
            or "MEDIAN" not in (o.get("paramType") or "")
            or not re.search(r"month|week|day|year", o.get("unitOfMeasure") or "", re.I)
            or o.get("reportingStatus") not in (None, "POSTED")
        ):
            continue
        r = direct_comparison.read_doses_with_or_without_placebo(
            [(g["id"], g.get("title", ""), g.get("description", "")) for g in o.get("groups", [])]
        )
        if not r or r["back"] == "unmatched":
            continue
        T = {g["id"]: g.get("title", "") for g in o["groups"]}
        den = {c["groupId"]: num(c["value"]) for d in o.get("denoms", [])[:1] for c in d.get("counts", [])}
        for c in sorted(o.get("classes", []), key=lambda c: c.get("title") or ""):
            dn = {q["groupId"]: num(q["value"]) for d in c.get("denoms", [])[:1] for q in d.get("counts", [])}
            M = []
            for a in c.get("categories", [])[:1]:
                for m in a.get("measurements", []):
                    g = m["groupId"]
                    d = r["D"].get(g)
                    k = dn.get(g) or den.get(g)
                    for s, z in v.get("dose", {}).items():
                        d = z if s in T[g] else d
                    if (
                        d is None
                        or not k
                        or k < 10
                        or any(s in T[g] for s in v.get("drop", []))
                        or (n == "NCT02023697" and not re.search("Arm A|Arm B", T[g]))
                    ):
                        continue
                    M.append((n, w, d, num(m.get("value")), k, T[g][:70], t[:120], o.get("unitOfMeasure")))
            if len({m[2] for m in M}) >= 2:
                L += M
                done.add(w)
                break
    return L


def tpage(p):
    return [r for x in json.load(gzip.open(p, "rt")) for r in times(x)]


def tpairs(E):
    L = []
    for (n, w), G in E.groupby(["nct", "what"]):
        d = G.sort_values("dose", kind="stable").groupby("dose", as_index=False).first()
        t = d.iloc[-1]
        L += [
            (n, KIND[n], w, q.dose / t.dose, q.v, q.n, t.v, t.n, q.arm, t.arm, t.out, t.unit)
            for q in d.iloc[:-1].itertuples()
            if q.dose / t.dose < 0.9
        ]
    return pd.DataFrame(L, columns="nct kind what x low_median low_n top_median top_n low top out unit".split())


def tratio(Q, n=4000):
    """ratio of the medians, lower over higher dose; weights by the sizes of the two groups, several lower doses share the weight of a trial"""
    Q = Q[(Q.low_median > 0) & (Q.top_median > 0)]
    if Q.nct.nunique() < 8:
        return [np.nan] * 3 + [Q.nct.nunique(), 0]
    m = Q.groupby("nct").x.transform("size")
    w = (Q.low_n * Q.top_n / (Q.low_n + Q.top_n) / m).values
    G = pd.DataFrame(dict(n=Q.nct.values, a=w * np.log(Q.low_median / Q.top_median).values, b=w)).groupby("n").sum().values
    b = G[np.random.default_rng(5).integers(0, len(G), (n, len(G)))].sum(1)
    return [
        np.exp(G[:, 0].sum() / G[:, 1].sum()),
        *np.percentile(np.exp(b[:, 0] / b[:, 1]), [2.5, 97.5]),
        len(G),
        int(Q.low_n.sum() + Q.drop_duplicates("nct").top_n.sum()),
    ]


if __name__ == "__main__":
    F = sorted(REGISTER.glob("p*.json.gz")) + sorted(REGISTER_NO_PLACEBO.glob("p*.json.gz"))
    with Pool(6) as p:
        E = pd.DataFrame([r for L in p.imap(page, F) for r in L], columns="nct dose e n arm kind out".split())
    P = pairs(E)
    P.to_pickle(DERIVED / "cancer_responses.pkl")
    u = [v for v in V.values() if v["use"]]
    print(
        len(V),
        "trials read,",
        len(u),
        "kept; with two doses after the rules on size and ratio:",
        P.nct.nunique(),
        "; missing:",
        sorted(set(v["nct"] for v in u) - set(P.nct)),
    )
    Q = P[P.nct.isin(P.groupby("nct")[["el", "et"]].sum().sum(axis=1).loc[lambda s: s > 0.4].index)]
    print("at least one response:", Q.nct.nunique(), "trials")
    rng = np.random.default_rng(12)
    R = []
    for w, B in (("all", Q), ("alone", Q[Q.kind == "alone"]), ("add-on", Q[Q.kind == "add-on"])):
        for n, lo, hi in (
            ("half", 0.42, 0.6),
            ("a third or less", 0.02, 0.42),
            ("0.6 to 0.9", 0.6, 0.9),
            ("half or less", 0.02, 0.6),
            ("all lower doses", 0.02, 0.9),
        ):
            q = B[(B.x >= lo) & (B.x < hi)]
            r = risk_ratio(q, rng)
            print(f"   {w:8s}{n:18s}{as_text(r)}")
            R.append((w, n, *(r or [np.nan] * 6)))
    pd.DataFrame(R, columns="kind dose ratio lo hi trials responses people".split()).to_csv(
        RESULTS / "cancer_responses.csv", index=False, float_format="%.4f"
    )
    q = Q[Q.kind == "alone"]
    big = q.assign(w=q.et * q.nl / (q.nl + q.nt)).sort_values("w", ascending=False).head(8)
    print("largest weights, medicine alone:")
    print(big[["nct", "x", "el", "nl", "et", "nt", "top"]].round(2).to_string(index=False))
    z = [(n, as_text(risk_ratio(q[q.nct != n], rng)).split("  ")[0]) for n in big.nct.unique()]
    print("left out one at a time:", z)
    with Pool(6) as p:
        M = pd.DataFrame([r for L in p.imap(tpage, F) for r in L], columns="nct what dose v n arm out unit".split())
    W = tpairs(M)
    W.to_pickle(DERIVED / "cancer_times.pkl")
    print(
        "\nmedian time, lower over higher dose:",
        W.nct.nunique(),
        "trials; median not reached on the lower dose",
        int(W.low_median.isna().sum()),
        ", on the higher",
        int(W.top_median.isna().sum()),
        ", on both",
        int((W.low_median.isna() & W.top_median.isna()).sum()),
    )
    R = []
    for w in ("progression", "survival"):
        for k, q in (("all", W), ("alone", W[W.kind == "alone"]), ("add-on", W[W.kind == "add-on"])):
            for n, lo, hi in (("half", 0.42, 0.6), ("half or less", 0.02, 0.6), ("0.6 to 0.9", 0.6, 0.9), ("all lower doses", 0.02, 0.9)):
                r = tratio(q[(q.what == w) & (q.x >= lo) & (q.x < hi)])
                R.append((w, k, n, *r))
                print(f"   {w:12s}{k:8s}{n:18s}%.3f [%.3f, %.3f]  %d trials, %d patients" % tuple(r))
    pd.DataFrame(R, columns="what kind dose ratio lo hi trials people".split()).to_csv(
        RESULTS / "cancer_times.csv", index=False, float_format="%.4f"
    )
