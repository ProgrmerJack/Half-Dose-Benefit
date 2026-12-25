"""All randomized trials of phase 2 or 3 that mention a placebo or a vehicle and are running or about to start.

    python pipeline/00_fetch_inputs/running_trials.py
    python pipeline/00_fetch_inputs/running_trials.py --pages 1    stops after one page of 1,000 trials, for a try

Reads   clinicaltrials.gov/api/v2 (no login)
Writes  data/fresh/running_trials/running_DATE.json.gz
Paper   Methods, Trials still running; Supplementary Methods 1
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

QUERY = "AREA[StudyType]INTERVENTIONAL AND AREA[DesignAllocation]RANDOMIZED AND (AREA[OverallStatus]RECRUITING OR AREA[OverallStatus]ACTIVE_NOT_RECRUITING OR AREA[OverallStatus]NOT_YET_RECRUITING OR AREA[OverallStatus]ENROLLING_BY_INVITATION) AND (placebo OR vehicle) AND (AREA[InterventionType]DRUG OR AREA[InterventionType]BIOLOGICAL) AND (AREA[Phase]PHASE2 OR AREA[Phase]PHASE3)"
FIELDS = "NCTId,BriefTitle,OverallStatus,StartDate,PrimaryCompletionDate,LeadSponsorName,LeadSponsorClass,Condition,Phase,DesignInterventionModel,EnrollmentCount,ArmGroup,Intervention,PrimaryOutcomeMeasure,PrimaryOutcomeTimeFrame"

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pages", type=int, default=0)
    o = parser.parse_args()
    folder = FRESH / "running_trials"
    folder.mkdir(parents=True, exist_ok=True)
    L, token, k = [], None, 0
    while k == 0 or token and k != o.pages:
        q = {"query.term": QUERY, "fields": FIELDS, "pageSize": 1000} | ({"pageToken": token} if token else {})
        d = json.loads(get("https://clinicaltrials.gov/api/v2/studies?" + urllib.parse.urlencode(q)))
        L += d["studies"]
        token, k = d.get("nextPageToken"), k + 1
        time.sleep(1)
    p = folder / f"running_{time.strftime('%Y-%m-%d')}.json.gz"
    json.dump(L, gzip.open(p, "wt"))
    print(len(L), "trials in", p.name)
