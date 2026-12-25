"""US labels of every approved medicine in the trials: up to six different brands each. Stops when refused twice.

    python pipeline/00_fetch_inputs/drug_labels.py                 all; medicines already in the folder are not asked for again
    python pipeline/00_fetch_inputs/drug_labels.py --medicines 3   only so many, for a try

Two labels that openFDA lacks were saved from DailyMed by hand (Rybelsus, Perseris), and two more brands from openFDA by their name
(Arnuity Ellipta, Wegovy).

Reads   data/derived/medicines.pkl (stage 01, name_medicines.py); api.fda.gov/drug/label
Writes  data/fresh/labels/MEDICINE.json.gz
Paper   Methods, Approved doses
"""

import argparse
import gzip
import json
import pathlib
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, FRESH

KEEP = (
    "indications_and_usage",
    "dosage_and_administration",
    "dosage_and_administration_table",
    "dosage_forms_and_strengths",
    "effective_time",
    "set_id",
    "id",
)


def ask(search, n):
    """labels that match, None if there is none"""
    u = "https://api.fda.gov/drug/label.json?" + urllib.parse.urlencode({"search": search, "limit": n})
    r = urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "research-script", "Accept-Encoding": "gzip"}), timeout=60)
    b = r.read()
    return json.loads(gzip.decompress(b) if r.headers.get("Content-Encoding") == "gzip" else b)["results"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--medicines", type=int, default=0)
    o = parser.parse_args()
    folder = FRESH / "labels"
    folder.mkdir(parents=True, exist_ok=True)
    D = pd.read_pickle(DERIVED / "medicines.pkl")
    names = D.drug[D.drug != ""].value_counts().index.tolist()
    bad = 0
    for j, n in enumerate(names[: o.medicines] if o.medicines else names):
        p = folder / (re.sub(r"[^a-z0-9]", "_", n) + ".json.gz")
        if p.exists():
            continue
        R = []
        for s, k in (
            (f'openfda.generic_name:"{n}" AND openfda.application_number:(NDA* OR BLA*)', 8),
            (f'openfda.generic_name:"{n}"', 2),
            (f'openfda.substance_name:"{n}"', 3),
        ):
            try:
                R = ask(s, k)
                bad = 0
            except urllib.error.HTTPError as e:
                if e.code != 404:
                    bad += 1
                    print("refused", n, e.code, flush=True)
                    time.sleep(30)
            except Exception as e:
                print("trouble", n, type(e).__name__, flush=True)
                time.sleep(5)
            time.sleep(0.6)
            if R or bad >= 2:
                break
        if bad >= 2:
            raise SystemExit("refused twice; stopped")
        q, seen = [], set()
        for r in R:
            a = r.get("openfda", {})
            b = (a.get("brand_name") or [""])[0].lower()
            if b in seen:
                continue
            seen.add(b)
            q.append(
                {k: r.get(k) for k in KEEP}
                | dict(brand=b, generic=a.get("generic_name"), route=a.get("route"), appl=a.get("application_number"))
            )
        json.dump(q[:6], gzip.open(p, "wt"))
        if j % 25 == 0:
            print(j, "of", len(names), n, [x["brand"] for x in q], flush=True)
