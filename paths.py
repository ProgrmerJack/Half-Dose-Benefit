"""Every path in one place. Set HALF_DOSE_ROOT to keep data and results somewhere else."""

import os
import pathlib
import sys

CODE = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path(os.environ.get("HALF_DOSE_ROOT", CODE))

DATA = ROOT / "data"
RAW = DATA / "raw"  # records as their publishers gave them; never changed
READINGS = DATA / "readings"  # what was read trial by trial and label by label
DERIVED = DATA / "derived"  # built by the pipeline
FRESH = DATA / "fresh"  # new downloads of stage 00, kept apart from the records behind the paper

REGISTER = RAW / "register"  # ClinicalTrials.gov: trials that mention a placebo, a vehicle or a sham
REGISTER_NO_PLACEBO = RAW / "register_noplacebo"  # all other randomized trials of medicines with results
ADVERSE_EVENTS = RAW / "adverse_events"  # their tables of adverse events
RUNNING = RAW / "running_trials"  # trials without results
LABELS = RAW / "labels"  # US drug labels
FDA_PRODUCTS = RAW / "fda" / "drugsatfda.zip"  # Drugs@FDA
SURVEY = RAW / "household_survey" / "h254adta.zip"  # Medical Expenditure Panel Survey; not redistributed, see data/README.md

RESULTS = ROOT / "results"  # numbers behind the paper
FIGURES = ROOT / "figures" / "output"
DOCS = ROOT / "docs"
MANUSCRIPT = ROOT / "manuscript"  # text of the paper; not part of the public repository

for folder in (DERIVED, RESULTS, FIGURES, DOCS):
    folder.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(CODE / "lib"))
