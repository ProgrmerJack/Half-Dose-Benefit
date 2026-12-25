"""Which groups of a trial took different doses of one and the same medicine, and what did each dose do against placebo?

Reads every trial that mentions a placebo: primary and secondary outcomes, people who stopped because of side effects or lack of
effect, people with adverse events, deaths. If the sponsor reports differences or ratios with their error for all doses, these are
used, otherwise the values of the groups.

Reads   data/raw/register/
Writes  data/derived/trials.pkl (one line per trial), effects.pkl (trial, outcome and dose), harms.pkl (trial, kind of harm and dose)
Paper   Methods, Reading the doses and Effects; Supplementary Methods 2 and 3
"""

import collections
import gzip
import json
import math
import pathlib
import re
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, REGISTER
from group_doses import PLA, read_doses
from outcome_records import SAFE, num, zci


def table(o):
    """group values of the last usable class of an outcome: {id:(value,standard error,n)}, kind"""
    pt = (o.get("paramType") or "").upper()
    dt = (o.get("dispersionType") or "").lower()
    un = (o.get("unitOfMeasure") or "").lower()
    den = {c["groupId"]: num(c["value"]) for d in o.get("denoms", [])[:1] for c in d.get("counts", [])}
    C = [c for c in o.get("classes", []) if len(c.get("categories", [])) == 1]
    if not C:
        return None
    if len(C) > 1:
        D = [
            c
            for c in C
            if not re.search(r"baseline|day 0|week 0|screening", c.get("title") or "", re.I)
            or re.search(r"change|cfb", c.get("title") or "", re.I)
        ]
        C = D or C
    for c in reversed(C):
        dn = {q["groupId"]: num(q["value"]) for d in c.get("denoms", [])[:1] for q in d.get("counts", [])}
        R = {}
        for m in c["categories"][0].get("measurements", []):
            g = m["groupId"]
            v = num(m.get("value"))
            n = dn.get(g) or den.get(g)
            if v is None or not n:
                continue
            s = None
            sp = num(m.get("spread"))
            lo, hi = num(m.get("lowerLimit")), num(m.get("upperLimit"))
            kind = "mean"
            if pt in ("COUNT_OF_PARTICIPANTS",) or (pt == "NUMBER" and re.search(r"participant|patient|subject|percent|%|proportion", un)):
                kind = "share"
                p = v / 100 if re.search(r"percent|%", un) else (v if re.search(r"proportion", un) and v <= 1 else v / n)
                if not 0 <= p <= 1 or n < 5:
                    continue
                q = (p * n + 0.5) / (n + 1)
                v = p
                s = math.sqrt(q * (1 - q) / n)
            elif pt in ("MEAN", "LEAST_SQUARES_MEAN", "GEOMETRIC_MEAN", "GEOMETRIC_LEAST_SQUARES_MEAN", "MEDIAN", "NUMBER"):
                if "standard error" in dt and sp:
                    s = sp
                elif "standard deviation" in dt and sp and n > 1:
                    s = sp / math.sqrt(n)
                elif "confidence" in dt and lo is not None and hi is not None and hi > lo:
                    z = zci(num(re.search(r"\d+(?:\.\d+)?", dt).group()) if re.search(r"\d", dt) else 95)
                    s = (hi - lo) / 2 / z if z else None
                elif "inter-quartile" in dt and lo is not None and hi is not None and hi > lo and pt == "MEDIAN":
                    s = 1.2533 * (hi - lo) / 1.349 / math.sqrt(n)
                    kind = "median"
                if pt.startswith("GEOMETRIC"):
                    if v <= 0 or lo is None or hi is None or lo <= 0 or hi <= lo or "confidence" not in dt:
                        continue
                    z = zci(95)
                    s = (math.log(hi) - math.log(lo)) / 2 / z
                    v = math.log(v)
                    kind = "log mean"
            if s and s > 0:
                R[g] = (v, s, n)
        if len(R) >= 3:
            return R, kind, c.get("title") or "", len(C)
    return None


def reported(o, P, D):
    """differences or ratios against placebo as reported by the sponsor: {id:(effect,standard error)}, scale"""
    E = {}
    for a in o.get("analyses", []):
        g = a.get("groupIds", [])
        if len(g) != 2 or P not in g:
            continue
        d = [i for i in g if i != P][0]
        if d not in D:
            continue
        pt = ((a.get("paramType") or "") + " " + (a.get("estimateComment") or "")[:0]).lower()
        v = num(a.get("paramValue"))
        lo, hi = num(a.get("ciLowerLimit")), num(a.get("ciUpperLimit"))
        z = zci(num(a.get("ciPctValue")))
        if v is None or not z or (a.get("ciNumSides") == "ONE_SIDED"):
            continue
        ratio = bool(re.search(r"ratio|\bhr\b|\bor\b|\brr\b|relative risk|hazard|odds", pt))
        diff = bool(re.search(r"differ|change|treatment effect|\blsmd\b|\bmd\b", pt)) and not ratio
        if not (ratio or diff):
            continue
        if lo is not None and hi is not None and hi > lo and lo <= v <= hi:
            if ratio:
                if lo <= 0:
                    continue
                e, s = math.log(v), (math.log(hi) - math.log(lo)) / 2 / z
                if abs(math.log(v) - (math.log(hi) + math.log(lo)) / 2) > 0.35 * (math.log(hi) - math.log(lo)):
                    continue
            else:
                e, s = v, (hi - lo) / 2 / z
                if abs(v - (hi + lo) / 2) > 0.35 * (hi - lo):
                    continue
        elif diff and "standard error" in (a.get("dispersionType") or "").lower().replace("_", " ") and num(a.get("dispersionValue")):
            e, s = v, num(a.get("dispersionValue"))
        else:
            continue
        if s > 0:
            E.setdefault("log ratio" if ratio else "difference", {}).setdefault(d, (e, s))
    E = {k: v for k, v in E.items() if len(v) >= 2}
    if not E:
        return None
    k = max(E, key=lambda k: (len(E[k]), k == "difference"))
    return E[k], k


def trial(x):
    ps = x["protocolSection"]
    nid = ps["identificationModule"]["nctId"]
    rs = x.get("resultsSection", {})
    W = collections.Counter()
    rows = []
    harm = []
    ai = ps.get("armsInterventionsModule", {})
    ds = ps.get("designModule", {})
    de = x.get("derivedSection", {})
    st = ps.get("statusModule", {})
    info = dict(
        nct=nid,
        title=ps["identificationModule"].get("briefTitle", ""),
        phase="/".join(ds.get("phases", [])),
        design=ds.get("designInfo", {}).get("interventionModel", ""),
        mask=ds.get("designInfo", {}).get("maskingInfo", {}).get("masking", ""),
        purpose=ds.get("designInfo", {}).get("primaryPurpose", ""),
        n=ds.get("enrollmentInfo", {}).get("count"),
        start=st.get("startDateStruct", {}).get("date", ""),
        end=st.get("completionDateStruct", {}).get("date", ""),
        posted=st.get("resultsFirstPostDateStruct", {}).get("date", ""),
        sponsor=ps.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("name", ""),
        industry=ps.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("class", "") == "INDUSTRY",
        cond="|".join(ps.get("conditionsModule", {}).get("conditions", [])),
        mesh="|".join(m["term"] for m in de.get("conditionBrowseModule", {}).get("meshes", [])),
        area="|".join(m["term"] for m in de.get("conditionBrowseModule", {}).get("ancestors", [])),
        drugs="|".join(
            i["name"]
            for i in ai.get("interventions", [])
            if i.get("type") in ("DRUG", "BIOLOGICAL", "COMBINATION_PRODUCT", "DIETARY_SUPPLEMENT", "GENETIC") and not PLA.search(i["name"])
        ),
        dmesh="|".join(m["term"] for m in de.get("interventionBrowseModule", {}).get("meshes", [])),
        types="|".join(sorted(set(i.get("type", "") for i in ai.get("interventions", []) if not PLA.search(i["name"])))),
        status=st.get("overallStatus", ""),
    )
    for k, o in enumerate(rs.get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])):
        if o.get("reportingStatus") not in (None, "POSTED") or SAFE.search(o.get("title", "")):
            continue
        ot = o.get("type")
        G = [(g["id"], g.get("title", ""), g.get("description", "")) for g in o.get("groups", [])]
        r, why = read_doses(G)
        if ot == "PRIMARY":
            W["primary outcomes"] += 1
        if r is None:
            if ot == "PRIMARY":
                W[why] += 1
            continue
        P, D = r["P"], r["D"]
        name = {g[0]: g[1] for g in G}
        tb = table(o)
        rp = reported(o, P, D)
        hit = False
        base = dict(
            nct=nid,
            k=k,
            type=ot,
            out=o.get("title", "")[:200],
            unit_out=(o.get("unitOfMeasure") or "")[:60],
            frame=(o.get("timeFrame") or "")[:120],
            how=r["how"],
            back=r["back"],
            flex=r["flex"],
            unit=r["unit"],
            freq=r["freq"],
            skel=r["skel"][:80],
            pla=name[P][:80],
        )
        if tb and P in tb[0]:
            R, kind, cl, nc = tb
            v0, s0, n0 = R[P]
            for i, dose in D.items():
                if i in R:
                    v, s, n = R[i]
                    rows.append(
                        base
                        | dict(
                            route="groups",
                            scale="risk difference" if kind == "share" else kind,
                            cls=cl[:60],
                            ncls=nc,
                            arm=name[i][:80],
                            dose=dose,
                            eff=v - v0,
                            se=math.hypot(s, s0),
                            s1=s,
                            s0=s0,
                            n1=n,
                            n0=n0,
                            v1=v,
                            v0=v0,
                        )
                    )
                    hit = True
        if rp:
            for i, (e, s) in rp[0].items():
                rows.append(
                    base
                    | dict(
                        route="reported",
                        scale=rp[1],
                        cls="",
                        ncls=1,
                        arm=name[i][:80],
                        dose=D[i],
                        eff=e,
                        se=s,
                        s1=np.nan,
                        s0=np.nan,
                        n1=np.nan,
                        n0=np.nan,
                        v1=np.nan,
                        v0=np.nan,
                    )
                )
                hit = True
        if ot == "PRIMARY":
            W["read" if hit else "doses read, numbers not usable"] += 1
    # adverse events, deaths
    ev = rs.get("adverseEventsModule", {}).get("eventGroups", [])
    r, why = read_doses([(g["id"], g.get("title", ""), g.get("description", "")) for g in ev])
    if r:
        q = {g["id"]: g for g in ev}
        for lab, a, b in (
            ("any event", "otherNumAffected", "otherNumAtRisk"),
            ("serious event", "seriousNumAffected", "seriousNumAtRisk"),
            ("death", "deathsNumAffected", "deathsNumAtRisk"),
        ):
            p = q[r["P"]]
            e0, n0 = p.get(a), p.get(b)
            if e0 is None or not n0:
                continue
            for i, dose in r["D"].items():
                e, n = q[i].get(a), q[i].get(b)
                if e is not None and n:
                    harm.append(
                        dict(
                            nct=nid,
                            what=lab,
                            arm=q[i].get("title", "")[:80],
                            pla=p.get("title", "")[:80],
                            dose=dose,
                            unit=r["unit"],
                            freq=r["freq"],
                            how=r["how"],
                            back=r["back"],
                            e1=e,
                            n1=n,
                            e0=e0,
                            n0=n0,
                        )
                    )
    # stopping, by reason, first period in which people stopped and all groups started
    pf = rs.get("participantFlowModule", {})
    r, why = read_doses([(g["id"], g.get("title", ""), g.get("description", "")) for g in pf.get("groups", [])])
    if r:
        name = {g["id"]: g.get("title", "") for g in pf["groups"]}
        for pe in pf.get("periods", []):
            S = {
                a["groupId"]: num(a.get("numSubjects"))
                for m in pe.get("milestones", [])
                if m.get("type") == "STARTED"
                for a in m.get("achievements", [])
            }
            ids = [i for i in r["D"] if S.get(i)]
            if not S.get(r["P"]) or len(ids) < 2 or not pe.get("dropWithdraws"):
                continue
            Q = {}
            for w in pe["dropWithdraws"]:
                t = (w.get("type") or "").lower()
                lab = (
                    "stopped, side effects"
                    if re.search(r"adverse|side effect|toler|toxic", t) and not re.search("lack", t)
                    else (
                        "stopped, no effect"
                        if re.search(
                            r"lack of eff|ineffic|insufficient|therapeutic|treatment failure|unsatisf|lack of thera|disease progress|worsen",
                            t,
                        )
                        else None
                    )
                )
                Q.setdefault("stopped, any reason", collections.Counter())
                for a in w.get("reasons", []):
                    c = num(a.get("numSubjects")) or 0
                    Q["stopped, any reason"][a["groupId"]] += c
                    if lab:
                        Q.setdefault(lab, collections.Counter())[a["groupId"]] += c
            for lab, c in Q.items():
                for i in ids:
                    harm.append(
                        dict(
                            nct=nid,
                            what=lab,
                            arm=name[i][:80],
                            pla=name[r["P"]][:80],
                            dose=r["D"][i],
                            unit=r["unit"],
                            freq=r["freq"],
                            how=r["how"],
                            back=r["back"],
                            e1=c[i],
                            n1=S[i],
                            e0=c[r["P"]],
                            n0=S[r["P"]],
                        )
                    )
            break
    return info, rows, harm, W


def page(p):
    return [trial(x) for x in json.load(gzip.open(p, "rt"))]


if __name__ == "__main__":
    I, R, Q, W = [], [], [], collections.Counter()
    with Pool(8) as pool:
        for L in pool.imap(page, sorted(REGISTER.glob("p*.json.gz"))):
            for a, b, c, d in L:
                I.append(a)
                R += b
                Q += c
                W += d
    I = pd.DataFrame(I).drop_duplicates("nct")
    R = pd.DataFrame(R)
    Q = pd.DataFrame(Q)
    I.to_pickle(DERIVED / "trials.pkl")
    R.to_pickle(DERIVED / "effects.pkl")
    Q.to_pickle(DERIVED / "harms.pkl")
    print(
        len(I),
        "trials; with two or more doses and an effect:",
        R.nct.nunique(),
        "(primary outcome:",
        R[R.type == "PRIMARY"].nct.nunique(),
        "); with harms by dose:",
        Q.nct.nunique(),
    )
    print(dict(W))
    print(R[R.type == "PRIMARY"].groupby(["route", "scale"]).nct.nunique().to_string())
    print(R[R.type == "PRIMARY"].drop_duplicates(["nct", "how"]).how.value_counts().to_dict())
    print(Q.groupby("what").nct.nunique().to_string())
