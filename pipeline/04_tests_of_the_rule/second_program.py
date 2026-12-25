"""Does a second program, written separately, find the same? It reads the doses by its own rules and uses only the differences that sponsors
report.

Reads   data/raw/register/; data/derived/highest_dose.pkl
Writes  data/derived/second_program.pkl; results/second_program.csv (how often both programs agree)
Paper   Main text, Half the dose, most of the benefit; Methods, Checks; Extended Data Table 1; Supplementary Note 1
"""

import collections
import gzip
import json
import pathlib
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, REGISTER, RESULTS
import share_kept

NUM = re.compile(
    r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*(mg/kg/day|mg/kg|mcg/kg|ug/kg|µg/kg|μg/kg|mg/m2|mg/day|mg|milligrams?|mcg|µg|μg|ug|micrograms?|g|iu|units?|u|ml|%|ppm|nmol|meq|mmol)(?![a-z/])",
    re.I,
)

CONV = {
    "milligram": "mg",
    "milligrams": "mg",
    "µg": "mcg",
    "μg": "mcg",
    "ug": "mcg",
    "microgram": "mcg",
    "micrograms": "mcg",
    "mg/day": "mg",
    "unit": "u",
    "units": "u",
    "iu": "u",
    "µg/kg": "mcg/kg",
    "μg/kg": "mcg/kg",
    "ug/kg": "mcg/kg",
}


def amounts(t):
    o = []
    for a, u in NUM.findall(t):
        u = u.lower()
        o.append((float(a.replace(",", "")), CONV.get(u, u)))
    return o


CODE = re.compile(r"\b[a-z]{1,6}[- ]?\d{3,}[a-z0-9]*\b", re.I)


def skeleton(t):  # the text without its amounts; code names of test drugs keep their numbers
    u = re.sub(NUM, " ", t.lower())
    c = " ".join(sorted(set(re.sub(r"[- ]", "", q) for q in CODE.findall(u))))
    return re.sub(r"[\d.,\s\-()/:]+", " ", u).strip() + "|" + c


isP = lambda t: bool(re.search(r"\bplacebo\b|\bvehicle\b|\bsham\b", t, re.I))


if __name__ == "__main__":
    R = []
    why = collections.Counter()
    for p in sorted(REGISTER.glob("p*.json.gz")):
        for x in json.load(gzip.open(p, "rt")):
            nid = x["protocolSection"]["identificationModule"]["nctId"]
            done = False
            for o in x.get("resultsSection", {}).get("outcomeMeasuresModule", {}).get("outcomeMeasures", []):
                if o.get("type") != "PRIMARY" or re.search(
                    r"adverse|safety|toler|pharmacokin|auc|cmax|concentration|clearance|discontinu", o.get("title", ""), re.I
                ):
                    continue
                g = {q["id"]: q.get("title", "") for q in o.get("groups", [])}
                P = [i for i, t in g.items() if isP(t) and not amounts(re.sub(r"placebo", " ", t, flags=re.I))[1:]]
                P = [i for i in P if not re.search(r"\+|followed|then|/", g[i], re.I)]
                if len(P) != 1:
                    continue
                D = {}
                for i, t in g.items():
                    if i in P:
                        continue
                    a = amounts(t)
                    if len(set(a)) == 1:
                        D[i] = (a[0][0], a[0][1], skeleton(t))
                if len(D) < 2:
                    continue
                c = collections.Counter((u, k) for _, u, k in D.values()).most_common(1)[0]
                D = {i: v[0] for i, v in D.items() if (v[1], v[2]) == c[0]}
                if len(D) < 2 or len(set(D.values())) != len(D):
                    continue
                E = {}
                for a in o.get("analyses", []):
                    q = a.get("groupIds", [])
                    if len(q) != 2 or not (P[0] in q):
                        continue
                    d = [i for i in q if i != P[0]][0]
                    if d not in D or d in E:
                        continue
                    pt = (a.get("paramType") or "").lower()
                    if not re.search(r"differen", pt) or re.search(r"ratio|log", pt):
                        continue
                    try:
                        v = float(a["paramValue"].replace(",", ""))
                        lo, hi = float(a["ciLowerLimit"].replace(",", "")), float(a["ciUpperLimit"].replace(",", ""))
                        pc = float(a.get("ciPctValue") or 95)
                    except Exception:
                        continue
                    k = {90: 3.29, 95: 3.92, 97.5: 4.48, 98: 4.65, 99: 5.15}.get(pc, 3.92)
                    if hi > lo and lo <= v <= hi:
                        E[d] = (v, (hi - lo) / k)
                if len(E) < 2:
                    why["too few reported differences"] += 1
                    continue
                top = max(D.values())
                it = [i for i, v in D.items() if v == top][0]
                if it not in E:
                    continue
                for i, (v, s) in E.items():
                    if i != it:
                        R.append((nid, D[i] / top, v, s, *E[it], o["title"][:70], g[i][:50], g[it][:50]))
                done = True
                break
            why["used" if done else "no usable outcome"] += 1
    R = pd.DataFrame(R, columns="nct x v s vt st out lower top".split())
    R.to_pickle(DERIVED / "second_program.pkl")
    print(dict(why))
    print("dose steps", len(R), "trials", R.nct.nunique())
    rng = np.random.default_rng(5)
    g = np.sign(R.vt)
    s = (R.s + R.st) / 2
    R["a"], R["b"] = share_kept.terms(g * R.v / s, g * R.vt / s)
    S = R[np.abs(R.vt / R.st) > 3.3]
    M = pd.read_pickle(DERIVED / "highest_dose.pkl")
    print("second program:", R.nct.nunique(), "trials, top dose clearly works in", S.nct.nunique())
    print(f"{'':16s}{'second program, unread':28s}main set")
    for lo, hi, n in share_kept.BINS:
        print(f"{n:16s}{share_kept.line(S[(S.x >= lo) & (S.x < hi)]):28s}{share_kept.line(M[(M.x >= lo) & (M.x < hi)])}")
    J = M.assign(r=M.e / M.et, xx=M.x.round(2)).merge(S.assign(r2=S.v / S.vt, xx=S.x.round(2)), on=["nct", "xx"])
    d = np.abs(J.r - J.r2)
    pd.DataFrame([(len(J), J.nct.nunique(), (d < 0.02).mean())], columns="comparisons trials within_0.02".split()).to_csv(
        RESULTS / "second_program.csv", index=False, float_format="%.4f"
    )
    print(
        "dose steps in both",
        len(J),
        "in",
        J.nct.nunique(),
        "trials; same share within 0.02:",
        round((d < 0.02).mean(), 3),
        "within 0.1:",
        round((d < 0.1).mean(), 3),
    )
    print("dose ratio differs in", len(set(M.nct) & set(S.nct)) - J.nct.nunique(), "of", len(set(M.nct) & set(S.nct)), "shared trials")
    print(
        J.assign(d=d)
        .sort_values("d", ascending=False)
        .head(8)[
            ["nct", "xx", "r", "r2", "low_x" if "low_x" in J else "arm" if "arm" in J else "out_x", "top_x" if "top_x" in J else "out_y"]
        ]
        .to_string()
    )
