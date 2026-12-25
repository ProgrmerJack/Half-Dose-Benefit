"""Prescribed medicines of the Medical Expenditure Panel Survey 2024 (file HC-254A, 6.6 MB), from its publisher.

This is the one input that is not in the archive: whoever uses it agrees to the data use agreement of the Agency for Healthcare
Research and Quality, https://meps.ahrq.gov/data_stats/data_use.jsp. `run_pipeline.sh` calls this script if the file is missing.

Reads   meps.ahrq.gov
Writes  data/raw/household_survey/h254adta.zip, and checks that it is the file behind the paper
Paper   Methods, Doses people take
"""

import hashlib
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import SURVEY
from download import get

URL = "https://meps.ahrq.gov/data_files/pufs/h254a/h254adta.zip"
SHA256 = "8afe0228acf154e08d0c84c425494ce7511be85c1ea0e414b59ec6106717d818"

if __name__ == "__main__":
    if not SURVEY.exists():
        SURVEY.parent.mkdir(parents=True, exist_ok=True)
        SURVEY.write_bytes(get(URL))
    same = hashlib.sha256(SURVEY.read_bytes()).hexdigest() == SHA256
    print(SURVEY.name, "is here;", "the file behind the paper" if same else "NOT the file behind the paper: the publisher has changed it")
