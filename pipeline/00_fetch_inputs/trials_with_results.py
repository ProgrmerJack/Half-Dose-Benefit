"""All randomized trials of ClinicalTrials.gov with posted results, in two sets: those that mention a placebo, a vehicle or a sham, and
all other trials of drugs or biological products.

    python pipeline/00_fetch_inputs/trials_with_results.py                    the first set
    python pipeline/00_fetch_inputs/trials_with_results.py --no-placebo       the second set
    python pipeline/00_fetch_inputs/trials_with_results.py --pages 1          stops after one page of 200 trials, for a try

An interrupted download goes on where it stopped, unless the register has a new date by then.

Reads   clinicaltrials.gov/api/v2 (no login)
Writes  data/fresh/register/ or data/fresh/register_no_placebo/: pages p000.json.gz and on, version.json with the query and the
        date of the register
Paper   Methods, Trials; Supplementary Methods 1
"""

import argparse
import gzip
import json
import pathlib
import sys
import time
import urllib.parse

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import FRESH
from download import get

API = "https://clinicaltrials.gov/api/v2/"
WITH_PLACEBO = "AREA[StudyType]INTERVENTIONAL AND AREA[DesignAllocation]RANDOMIZED AND AREA[ResultsFirstPostDate]RANGE[MIN,MAX] AND (placebo OR vehicle OR sham)"
WITHOUT = "AREA[StudyType]INTERVENTIONAL AND AREA[DesignAllocation]RANDOMIZED AND AREA[ResultsFirstPostDate]RANGE[MIN,MAX] AND NOT (placebo OR vehicle OR sham) AND (AREA[InterventionType]DRUG OR AREA[InterventionType]BIOLOGICAL)"
FIELDS = "NCTId,BriefTitle,OrgStudyId,OverallStatus,StartDate,CompletionDate,ResultsFirstPostDate,LeadSponsorName,LeadSponsorClass,Condition,Keyword,Phase,DesignInterventionModel,DesignMasking,DesignPrimaryPurpose,EnrollmentCount,ArmGroup,Intervention,StdAge,ConditionMeshTerm,ConditionAncestorTerm,InterventionMeshTerm,ParticipantFlowModule,OutcomeMeasuresModule,EventsFrequencyThreshold,EventsTimeFrame,EventsDescription,EventGroup"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-placebo", action="store_true")
    parser.add_argument("--pages", type=int, default=0)
    o = parser.parse_args()
    query, folder = (WITHOUT, FRESH / "register_no_placebo") if o.no_placebo else (WITH_PLACEBO, FRESH / "register")
    folder.mkdir(parents=True, exist_ok=True)
    version = json.loads(get(API + "version"))
    note, state = folder / "version.json", folder / "state.json"
    if note.exists() and json.loads(note.read_text())["dataTimestamp"] != version["dataTimestamp"]:
        raise SystemExit("the register has a newer date than the files already here: start in an empty folder")
    note.write_text(json.dumps(version | {"query": query, "fields": FIELDS}))
    s = json.loads(state.read_text()) if state.exists() else dict(token=None, k=0, n=0)
    while True:
        q = {"query.term": query, "fields": FIELDS, "pageSize": 200, "countTotal": "true"}
        if s["token"]:
            q["pageToken"] = s["token"]
        d = json.loads(get(API + "studies?" + urllib.parse.urlencode(q)))
        L = d.get("studies", [])
        json.dump(L, gzip.open(folder / f"p{s['k']:03d}.json.gz", "wt", compresslevel=5))
        s = dict(token=d.get("nextPageToken"), k=s["k"] + 1, n=s["n"] + len(L), total=d.get("totalCount", s.get("total")))
        state.write_text(json.dumps(s))
        print(s["k"], s["n"], "of", s["total"], flush=True)
        if not s["token"] or s["k"] == o.pages:
            break
        time.sleep(1.5)
    pages = [json.load(gzip.open(folder / f"p{k:03d}.json.gz", "rt")) for k in range(s["k"])]
    ids = [x["protocolSection"]["identificationModule"]["nctId"] for L in pages for x in L]
    print(len(ids), "records,", len(set(ids)), "different trials; the register holds", s["total"])
