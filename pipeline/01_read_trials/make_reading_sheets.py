"""Sheets for reading the trials one by one: every trial whose highest dose clearly works, with the words of its groups, the doses read
and the effects computed. Not part of the rerun; the sheets that were read, and what was found, are in data/readings/.

Reads   data/derived/comparisons.pkl, effects.pkl and trials.pkl; data/raw/register/
Writes  data/derived/sheets/trials_0.jsonl to trials_3.jsonl
Paper   Methods, Reading of individual records
"""

import gzip
import json
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, REGISTER
import group_doses

if __name__ == "__main__":
    SHEETS = DERIVED / "sheets"
    SHEETS.mkdir(exist_ok=True)
    P = pd.read_pickle(DERIVED / "comparisons.pkl")
    S = P[P.zt.abs() > 3.3]
    E = pd.read_pickle(DERIVED / "effects.pkl")
    K = S.drop_duplicates("nct").set_index("nct")
    T = pd.read_pickle(DERIVED / "trials.pkl").set_index("nct")
    L = []
    cut = lambda s, n: " ".join((s or "").split())[:n]
    for p in sorted(REGISTER.glob("p*.json.gz")):
        for x in json.load(gzip.open(p, "rt")):
            n = x["protocolSection"]["identificationModule"]["nctId"]
            if n not in K.index:
                continue
            q = K.loc[n]
            o = x["resultsSection"]["outcomeMeasuresModule"]["outcomeMeasures"][int(q.k)]
            r, _ = group_doses.read_doses([(g["id"], g.get("title", ""), g.get("description", "")) for g in o["groups"]])
            e = E[(E.nct == n) & (E.k == q.k) & (E.route == q.route)]
            t = T.loc[n]
            G = []
            for g in o["groups"]:
                d = r["D"].get(g["id"])
                w = e[(e.arm == g["title"][:80]) & (e.dose == d)] if d is not None else e[:0]
                role = "PLACEBO USED" if g["id"] == r["P"] else ("DOSE" if d is not None else "not used")
                G.append(
                    dict(role=role, title=cut(g["title"], 110), text=cut(g.get("description"), 230 if role != "not used" else 60))
                    | (dict(dose_read=round(d, 5), effect=float("%.4g" % w.eff.iloc[0]), se=float("%.3g" % w.se.iloc[0])) if len(w) else {})
                )
            L.append(
                dict(
                    nct=n,
                    title=cut(t.title, 140),
                    illness=cut(t.cond, 110),
                    phase=t.phase,
                    design=t.design,
                    outcome=cut(o["title"], 200),
                    what=cut(o.get("description"), 260),
                    unit=cut(o.get("unitOfMeasure"), 50),
                    time=cut(o.get("timeFrame"), 70),
                    effect_is=f"{q.route}: {q.scale}, dose against placebo",
                    dose_unit=r["unit"],
                    times_per_day=r["freq"],
                    groups=G,
                )
            )
    L.sort(key=lambda d: d["nct"])
    for i in range(4):
        (SHEETS / f"trials_{i}.jsonl").write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in L[i::4]) + "\n")
    print(len(L), "trials; characters per sheet", [(SHEETS / f"trials_{i}.jsonl").stat().st_size for i in range(4)])
