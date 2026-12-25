"""Every adverse event by name and group, for the trials with two or more doses that stage 01 has found.

    python pipeline/00_fetch_inputs/adverse_events.py               all; trials already in the folder are not asked for again
    python pipeline/00_fetch_inputs/adverse_events.py --trials 60   only so many, for a try

Reads   data/derived/effects.pkl and harms.pkl (stage 01, read_trials.py); clinicaltrials.gov/api/v2
Writes  data/fresh/adverse_events/e000.json.gz and on
Paper   Methods, Side effects and leaving the trial
"""

import argparse
import gzip
import json
import pathlib
import sys
import time
import urllib.parse

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, FRESH
from download import get

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=0)
    o = parser.parse_args()
    folder = FRESH / "adverse_events"
    folder.mkdir(parents=True, exist_ok=True)
    here = sorted(folder.glob("e*.json.gz"))
    have = {x["protocolSection"]["identificationModule"]["nctId"] for f in here for x in json.load(gzip.open(f, "rt"))}
    ids = sorted((set(pd.read_pickle(DERIVED / "harms.pkl").nct) | set(pd.read_pickle(DERIVED / "effects.pkl").nct)) - have)
    ids = ids[: o.trials] if o.trials else ids
    print(len(ids), "to fetch,", len(have), "here", flush=True)
    for k, j in enumerate(range(0, len(ids), 60), len(here)):
        q = {"filter.ids": ",".join(ids[j : j + 60]), "fields": "NCTId,AdverseEventsModule", "pageSize": 60}
        d = json.loads(get("https://clinicaltrials.gov/api/v2/studies?" + urllib.parse.urlencode(q)))
        json.dump(d["studies"], gzip.open(folder / f"e{k:03d}.json.gz", "wt", compresslevel=5))
        print(k + 1, len(d["studies"]), flush=True)
        time.sleep(1)
