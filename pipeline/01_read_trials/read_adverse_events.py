"""How many people had each adverse event, by dose, for the trials with two or more doses?

Reads   data/raw/adverse_events/
Writes  data/derived/adverse_events.pkl (trial, event and dose)
Paper   Methods, Side effects and leaving the trial
"""

import gzip
import json
import pathlib
import re
import sys
from multiprocessing import Pool

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import ADVERSE_EVENTS, DERIVED
import group_doses


def page(p):
    L = []
    for x in json.load(gzip.open(p, "rt")):
        n = x["protocolSection"]["identificationModule"]["nctId"]
        m = x.get("resultsSection", {}).get("adverseEventsModule", {})
        G = m.get("eventGroups", [])
        r, _ = group_doses.read_doses([(g["id"], g.get("title", ""), g.get("description", "")) for g in G])
        if not r or r["back"] == "unmatched":
            continue
        D = r["D"]
        P = r["P"]
        for ser, K in ((0, "otherEvents"), (1, "seriousEvents")):
            for e in m.get(K, []):
                S = {s["groupId"]: (s.get("numAffected"), s.get("numAtRisk")) for s in e.get("stats", [])}
                a0, n0 = S.get(P, (None, None))
                if a0 is None or not n0 or n0 < 10:
                    continue
                for i, d in D.items():
                    a, k = S.get(i, (None, None))
                    if a is not None and k and k >= 10 and a <= k and a0 <= n0:
                        L.append(
                            (
                                n,
                                ser,
                                re.sub(r"\s+", " ", e.get("term", "").lower().strip()),
                                e.get("organSystem", ""),
                                d,
                                a,
                                k,
                                a0,
                                n0,
                                r["unit"],
                                r["freq"],
                            )
                        )
    return L


if __name__ == "__main__":
    with Pool(8) as p:
        E = pd.DataFrame(
            [r for L in p.imap(page, sorted(ADVERSE_EVENTS.glob("e*.json.gz"))) for r in L],
            columns="nct ser term organ dose e1 n1 e0 n0 unit freq".split(),
        )
    E.to_pickle(DERIVED / "adverse_events.pkl")
    print(E.nct.nunique(), "trials,", len(E), "lines")
