"""Does the rule hold for people who are already well on a medicine?

Trials in which people who had done well on a medicine (a response, a remission, healing, normal values) were then randomized to its
highest dose, to about half of it or to placebo. A search of the words of all records gives the candidates. Their designs were read
without their results, and the first outcome listed for the randomized part was taken (data/readings/already_well.csv, which also names
the near-misses and why they were left out).

Reads   data/raw/register/; data/readings/already_well.csv; data/derived/approved_dose.pkl and highest_dose.pkl
Writes  data/derived/already_well.pkl; results/already_well.csv and already_well_trials.csv
Paper   Abstract; Main text, People who are already well; Fig. 5c and d; Supplementary Note 10; Supplementary Tables 35 and 36
"""

import copy
import gzip
import json
import pathlib
import re
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "01_read_trials"))
from paths import DERIVED, READINGS, REGISTER, RESULTS
import share_kept
from read_trials import reported, table

N = 5000

WELL = re.compile(  # words for treatment before the lot was drawn
    r"\bre-?\s?randomi|randomi[sz]ed[- ]withdrawal|withdrawal (?:period|phase|study|part)|treatment withdrawal|relapse[- ]prevention"
    r"|prevention of (?:\w+ )?relapse|time (?:from randomi[sz]ation )?to (?:first |disease )*(?:relapse|flare)"
    r"|loss of (?:therapeutic )?response|responders? (?:to|who|at|from|were)|\bresponders?\b[^.]{0,30}(?:placebo|maintenance)"
    r"|maintenance (?:of|study|therapy|period|phase)|maintain(?:ed|ing)? (?:\w+ ){0,2}(?:healing|response|remission|normokal)"
    r"|(?:clinical|sustained|stable|complete) remission|who (?:were|are) in remission|\bhealed\b|reduced dose|dose reduction"
    r"|half[- ]dose|step(?:ped|ping)?[- ]?down"
    r"|open[- ]label (?:\(OL\) )?(?:run-?in|lead-?in|stabili[sz]ation|initial|treatment|induction|period|phase)",
    re.I,
)
PLACEBO = re.compile(r"placebo|\bpbo\b|vehicle|M-PL", re.I)
AND_PLACEBO = re.compile(r"\d\s*(?:mg|mcg|g)\b[^+]*\+\s*placebo", re.I)  # a dose given with a placebo tablet is no placebo group


def candidate(x):
    """a placebo group, two or more other groups, and words for treatment before the lot was drawn"""
    ps, rs = x["protocolSection"], x.get("resultsSection", {})
    design = [ps["identificationModule"].get("briefTitle", "")]
    design += [
        (a.get("label") or "") + " " + (a.get("description") or "") for a in ps.get("armsInterventionsModule", {}).get("armGroups", [])
    ]
    design += [p.get("title", "") for p in rs.get("participantFlowModule", {}).get("periods", [])]
    early = bool(WELL.search(" ".join(design)))
    for o in rs.get("outcomeMeasuresModule", {}).get("outcomeMeasures", []):
        G = [(g.get("title") or "", g.get("description") or "") for g in o.get("groups", [])]
        none = [t for t, _ in G if PLACEBO.search(t)]
        others = [t for t, _ in G if not PLACEBO.search(t) or AND_PLACEBO.search(t)]
        words = [o.get("title") or "", o.get("description") or "", o.get("populationDescription") or "", *(a + " " + b for a, b in G)]
        if none and len(G) >= 3 and len(others) >= 2 and (early or WELL.search(" ".join(words))):
            return True
    return False


def values(o, r):
    """the outcome in the three groups, and the differences from placebo that the sponsor reports"""
    d = {}
    t = table(o)
    if t and all(i in t[0] for i in (r.none, r.half, r.full)):
        d["kind"] = t[1]
        for g, i in (("0", r.none), ("h", r.half), ("f", r.full)):
            d["v" + g], d["s" + g], d["n" + g] = t[0][i]
    o = copy.deepcopy(o)
    for a in o.get("analyses", []):
        if len(a.get("groupIds", [])) == 1:  # one group named: compared with placebo
            a["groupIds"] = [r.none, *a["groupIds"]]
    q = None if r["values"] == "groups" else reported(o, r.none, {r.half: 0.5, r.full: 1.0})
    if q and r.half in q[0] and r.full in q[0]:
        d |= dict(scale=q[1], eh=q[0][r.half][0], seh=q[0][r.half][1], ef=q[0][r.full][0], sef=q[0][r.full][1], source="reported")
    elif "kind" in d:
        scale = "risk difference" if d["kind"] == "share" else d["kind"]
        d |= dict(scale=scale, eh=d["vh"] - d["v0"], seh=np.hypot(d["sh"], d["s0"]), ef=d["vf"] - d["v0"], sef=np.hypot(d["sf"], d["s0"]))
        d["source"] = "groups"
    people = {c["groupId"]: float(c["value"]) for q in o.get("denoms", [])[:1] for c in q["counts"]}
    return d | {"n" + g: people[i] for g, i in (("0", r.none), ("h", r.half), ("f", r.full)) if i in people}


def page(p):
    count, L = 0, []
    for x in json.load(gzip.open(p, "rt")):
        n = x["protocolSection"]["identificationModule"]["nctId"]
        c = candidate(x)
        count += c
        if n in READ.index:
            r = READ.loc[n]
            o = x["resultsSection"]["outcomeMeasuresModule"]["outcomeMeasures"][int(r.k)]
            assert c, (n, "is not found by the search")
            L.append(dict(nct=n, out=o["title"], k_type=o["type"], **values(o, r)))
    return count, L


READ = pd.read_csv(READINGS / "already_well.csv", keep_default_na=False)
LEFT_OUT = READ[READ.use == 0]
READ = READ[READ.use == 1].set_index("nct").astype(dict(k=int, better=int, weeks=int))


def summary(D, r):
    """share kept with its interval; of 100 people, how many stay well without the medicine, on half and on the full dose, and how many lose
    their good state by halving and by stopping"""
    s = share_kept.share(D, n=N)
    G = D[D.kind == "share"]
    X = 100 * G[["well0", "wellh", "wellf"]].values
    X = np.c_[X, X[:, 2] - X[:, 1], X[:, 2] - X[:, 0]]
    w = (1 / (1 / G.n0 + 1 / G.nh + 1 / G.nf)).values
    f = lambda i: (X[i] * w[i, None]).sum(0) / w[i].sum()
    q = np.percentile([f(j) for j in r.integers(0, len(G), (N, len(G)))], [2.5, 97.5], axis=0)
    of100 = [v for a, lo, hi in zip(f(np.arange(len(G))), *q) for v in (a, lo, hi)]
    people = lambda P: int(P[["n0", "nh", "nf"]].sum().sum())
    return [len(D), D.medicine.nunique(), people(D), D.weeks.median(), *s[:3], len(G), people(G), *of100]


if __name__ == "__main__":
    with Pool(8) as pool:
        P = pool.map(page, sorted(REGISTER.glob("p*.json.gz")))
    found = sum(c for c, _ in P)
    print("candidates by the search:", found, "; used:", len(READ), "; near-misses:", len(LEFT_OUT))
    D = pd.DataFrame([q for _, L in P for q in L]).set_index("nct").join(READ.drop(columns=["use", "none", "half", "full"])).sort_index()
    m = (D.seh + D.sef) / 2
    D["a"], D["b"] = share_kept.terms(D.better * D.eh / m, D.better * D.ef / m)
    D["z"] = D.better * D.ef / D.sef
    for g in "0hf":  # people who stay well: those without a relapse, flare or loss of response where the record counts these
        D["well" + g] = np.where(D.better > 0, D["v" + g], 1 - D["v" + g])
    D = D.reset_index()
    main = {(q.nct, q.out) for f in ("highest_dose", "approved_dose") for q in pd.read_pickle(DERIVED / f"{f}.pkl").itertuples()}
    D["used"] = [(n, o[:200]) in main for n, o in zip(D.nct, D.out)]  # the same outcome of the same trial stands in the main results
    D.to_pickle(DERIVED / "already_well.pkl")
    r = np.random.default_rng(7)
    label, before, clear = D.label == "full", D.before == "full", D.z > 3.3
    one = D.sort_values("z", ascending=False).drop_duplicates("medicine")
    R = []
    for name, d in (
        ("all trials", D),
        ("full dose is the highest on the label", D[label]),
        ("on the full dose before", D[before]),
        ("on the highest dose of the label before", D[label & before]),
        ("full dose clearly works", D[clear]),
        ("highest dose of the label, clearly works", D[clear & label]),
        ("comparison not used in the main results", D[~D.used]),
        ("40 weeks or longer", D[D.weeks >= 40]),
        ("shorter", D[D.weeks < 40]),
        ("one trial for each medicine", one),
        ("without psoriasis and atopic dermatitis", D[~D.illness.str.contains("psoria|dermatitis")]),
    ):
        s = summary(d, r)
        R.append((name, *s))
        print(
            f"{name:44s}{s[0]:3d} trials {s[1]:3d} medicines {s[2]:6,d} people, {s[3]:.0f} weeks: share {s[4]:.2f} [{s[5]:.2f}, {s[6]:.2f}];"
            f" of 100 well without {s[9]:.0f} [{s[10]:.0f}, {s[11]:.0f}], half {s[12]:.0f} [{s[13]:.0f}, {s[14]:.0f}], full {s[15]:.0f} [{s[16]:.0f}, {s[17]:.0f}],"
            f" lost by halving {s[18]:.1f} [{s[19]:.1f}, {s[20]:.1f}], by stopping {s[21]:.1f} [{s[22]:.1f}, {s[23]:.1f}] ({s[7]} trials, {s[8]:,} people)"
        )
    without = [share_kept.share(D[D.medicine != q], n=2)[0] for q in D.medicine.unique()]
    by_groups = D.assign(e=np.where(D.kind.notna(), D.vh - D.v0, D.eh), f=np.where(D.kind.notna(), D.vf - D.v0, D.ef))
    s1 = np.where(D.kind.notna(), np.hypot(D.sh, D.s0), D.seh) + np.where(D.kind.notna(), np.hypot(D.sf, D.s0), D.sef)
    by_groups["a"], by_groups["b"] = share_kept.terms(D.better * by_groups.e / (s1 / 2), D.better * by_groups.f / (s1 / 2))
    s = summary(by_groups, r)
    R.append(("all trials, values of the groups", *s))
    print(
        "without any one medicine: %.2f to %.2f; from the values of the groups: %.2f [%.2f, %.2f]" % (min(without), max(without), *s[4:7])
    )
    empty = [np.nan] * (len(s) - 1)
    R.append(("without any one medicine, lowest", *empty[:4], min(without), *empty[4:]))
    R.append(("without any one medicine, highest", *empty[:4], max(without), *empty[4:]))
    R.append(("found by the search of words", found, *empty))
    R.append(("near-misses, left out with a reason", len(LEFT_OUT), *empty))
    names = "group trials medicines people weeks share lo hi counted counted_people".split()
    names += [a + b for a in ("without", "half", "full", "halving", "stopping") for b in ("", "_lo", "_hi")]
    pd.DataFrame(R, columns=names).to_csv(RESULTS / "already_well.csv", index=False, float_format="%.4f")
    keep = "nct medicine illness weeks before label out k_type kind scale source n0 nh nf v0 vh vf eh seh ef sef better z used".split()
    D[keep].to_csv(RESULTS / "already_well_trials.csv", index=False, float_format="%.4f")
