"""Sheets for reading the labels: for every approved medicine the dosing part of its US label and all its dose trials, so that the highest
recommended dose can be read on the scale of each trial. Not part of the rerun; the sheets that were read are in data/readings/, and
what was found is in lib/label_doses.py.

Reads   data/derived/medicines.pkl, trials.pkl, effects.pkl, harms.pkl and comparisons.pkl; data/raw/register/; data/raw/labels/
Writes  data/derived/sheets/labels_0.jsonl to labels_3.jsonl
Paper   Methods, Approved doses
"""

import gzip
import json
import pathlib
import re
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, LABELS, REGISTER
import group_doses

cut = lambda s, n: " ".join((s or "").split())[:n]


def dosing(r):
    t = " ".join(" ".join((r.get("dosage_and_administration") or []) + (r.get("dosage_and_administration_table") or [])).split())
    t = re.sub(r"^\s*2\s*DOSAGE (?:AND|&) ADMINISTRATION\s*", "", t)
    head = t[:800]
    S = [
        s
        for s in re.split(r"(?<=[.;•])\s+(?=[A-Z•])", t[800:])
        if re.search(r"\d\s*(?:mg|mcg|units?|g|mL|%)\b", s)
        and re.search(
            r"maxim|exceed|recommended (?:dose|dosage|starting|initial|maintenance|adult|daily)|usual|up to|maintenance dos|may be increased|should be",
            s,
            re.I,
        )
        and not re.search(
            r"pediatric|children|years of age|renal|hepatic|creatinine|eGFR|child-pugh|CYP|inhibitor|elderly|geriatric|kidney|infan",
            s,
            re.I,
        )
    ]
    o = []
    for s in S:
        if s[:60] not in t[:800] and s[:60] not in " ".join(o):
            o.append(s[:230])
        if sum(map(len, o)) > 520:
            break
    return head + (" ... " + " / ".join(o) if o else "")


if __name__ == "__main__":
    SHEETS = DERIVED / "sheets"
    SHEETS.mkdir(exist_ok=True)
    D = pd.read_pickle(DERIVED / "medicines.pkl")
    D = D[D.drug != ""]
    T = pd.read_pickle(DERIVED / "trials.pkl").set_index("nct")
    E = pd.read_pickle(DERIVED / "effects.pkl")
    Q = pd.read_pickle(DERIVED / "harms.pkl")
    C = pd.read_pickle(DERIVED / "comparisons.pkl")
    sel = set(C[C.zt.abs() > 3.3].nct)
    a = pd.concat(
        [E[E.type == "PRIMARY"][["nct", "arm", "dose", "unit", "freq"]], Q.assign(freq=0)[["nct", "arm", "dose", "unit", "freq"]]]
    )
    a = a[a.nct.isin(D.nct)].drop_duplicates(["nct", "dose"])
    G = {n: d.sort_values("dose") for n, d in a.groupby("nct")}
    TX = {}
    for p in sorted(REGISTER.glob("p*.json.gz")):
        for x in json.load(gzip.open(p, "rt")):
            n = x["protocolSection"]["identificationModule"]["nctId"]
            if n in G:
                g = [
                    z
                    for z in x["resultsSection"].get("outcomeMeasuresModule", {}).get("outcomeMeasures", [{}])[0].get("groups", [])
                    if not group_doses.PLA.search(z.get("title", ""))
                ]
                TX[n] = cut(g[-1].get("description", ""), 150) if g else ""
    W = []
    miss = []
    for dr, d in D[D.nct.isin(G)].groupby("drug"):
        f = LABELS / (re.sub(r"[^a-z0-9]", "_", dr) + ".json.gz")
        R = json.load(gzip.open(f, "rt")) if f.exists() else None
        if not R:
            miss.append(dr)
        W.append(
            dict(
                medicine=dr,
                labels=[
                    dict(
                        brand=r["brand"],
                        route="/".join(r.get("route") or [])[:40],
                        date=r["effective_time"],
                        use=cut(" ".join(r.get("indications_and_usage") or []), 200),
                        dosing=dosing(r),
                    )
                    for r in (R or [])[:3]
                ],
                trials=[
                    dict(
                        nct=n,
                        illness=cut(T.cond[n], 80),
                        clear_benefit=n in sel,
                        arms=[f"{cut(q.arm, 60)} = {q.dose:.5g} {q.unit}" for q in G[n].itertuples()][:7],
                        given=TX.get(n, ""),
                    )
                    for n in d.nct
                ],
            )
        )
    W.sort(key=lambda w: -len(w["trials"]))
    size = [0] * 4
    P = [[] for _ in range(4)]
    for w in W:
        s = json.dumps(w, ensure_ascii=False)
        i = size.index(min(size))
        size[i] += len(s)
        P[i].append(s)
    for i in range(4):
        (SHEETS / f"labels_{i}.jsonl").write_text("\n".join(P[i]) + "\n")
    print(len(W), "medicines,", sum(len(w["trials"]) for w in W), "trials; characters", size, "; without a label", len(miss), miss[:40])
