# Data

`raw/` is part of the archive on Zenodo (DOI in the main README) and not of the repository on GitHub: to fill it in a clone, unpack the archive and copy its `data/raw/`. One file is in neither and is downloaded by `run_pipeline.sh` from its publisher (see `household_survey/`). The scripts named below are in `pipeline/00_fetch_inputs/`; they write new downloads to `data/fresh/`, so that the records behind the paper stay as they are.

## raw/: records as their publishers gave them

| Folder | Content and source | Date | Terms |
|---|---|---|---|
| `register/` | ClinicalTrials.gov: 22,067 randomized trials with posted results that mention a placebo, a vehicle or a sham. `version.json` holds the query and the fields asked for; the pages are as received (`trials_with_results.py`) | processed by ClinicalTrials.gov on 22 December 2026 | a United States Government database; see below |
| `register_noplacebo/` | ClinicalTrials.gov: the 14,052 other randomized trials of drugs or biological products with posted results (`trials_with_results.py --no-placebo`) | 22 December 2026 | the same |
| `adverse_events/` | ClinicalTrials.gov: the tables of adverse events of 4,030 trials with two or more doses (`adverse_events.py`) | 24 December 2026 | the same |
| `running_trials/` | ClinicalTrials.gov: 6,038 randomized placebo trials of phase 2 or 3 that were running or about to start (`running_trials.py`) | 25 December 2026 | the same |
| `labels/` | US drug labels from openFDA, up to six brands for each of 594 medicines, dosing parts only (`drug_labels.py`); two labels from DailyMed (`dailymed_rybelsus.xml`, `dailymed_perseris.xml`) | 24 December 2026 | openFDA: public domain (CC0) unless noted; DailyMed: US National Library of Medicine |
| `fda/drugsatfda.zip` | Drugs@FDA data files: products, marketing status, dates of approval. fda.gov/drugs/drug-approvals-and-databases/drugsfda-data-files (saved by hand) | file of 21 December 2026 | US federal data |
| `household_survey/h254adta.zip` | Medical Expenditure Panel Survey, prescribed medicines 2024 (HC-254A): not in the archive. `household_survey.py` downloads it (6.6 MB) from meps.ahrq.gov and checks that it is the file behind the paper | 2024 | whoever uses it agrees to the [data use agreement](https://meps.ahrq.gov/data_stats/data_use.jsp) of the Agency for Healthcare Research and Quality: statistical use only, no attempt to identify anyone |

**ClinicalTrials.gov.** The source of these records is ClinicalTrials.gov, a database of the US National Library of Medicine. They were processed there on the dates given and are stored as received; only the fields named in `version.json` were asked for. The register changes every day: for current information on a trial, look it up at [clinicaltrials.gov](https://clinicaltrials.gov). Its [terms and conditions](https://clinicaltrials.gov/about-site/terms-conditions) apply to these files.

## readings/: what was read one by one

| File | Content |
|---|---|
| `read_0.jsonl` to `read_3.jsonl` | one line for each of the 1,005 trials whose highest dose clearly works: `dose_ok`, the ratio of the doses is right; `right_doses`, the ratio if not; `fair`, the groups differ in the dose only; `kind` of outcome (felt, event, measured, challenge test, antibody response); `benefit`, the outcome is a benefit and its direction is clear; `note` |
| `direction.csv` | main outcome of the 185 trials whose approved dose does not clearly work: `better` is 1 if more of it is good, −1 if less is good, 0 if it is no benefit or was misread |
| `cancer.jsonl` | 168 candidate trials in cancer: `use`, kept; `k`, number of the outcome in the record, counted from 0; `cls`, classes that count as a response; `kind`, medicine alone or added to other treatment; `drop` and `dose`, groups left out and doses corrected; `why`, reason for leaving out |
| `cancer_time.jsonl` | 43 further cancer trials that report median times: the same columns |
| `already_well.csv` | 32 trials of people who were already well on a medicine and were then randomized to its full dose, to half of it or to placebo: `k`, number of the outcome in the record; `none`, `half`, `full`, the groups; `better`, 1 if more of the outcome is good, −1 if less is; `before`, `full` if people had taken the full dose until then; `label`, which group took the highest dose of the US label; `weeks` to the outcome; `values`, `groups` where the differences in the record are ratios. The 38 near-misses follow with `use` 0 and the reason in `why` |
| `sheets/trials_*.jsonl`, `sheets/labels_*.jsonl` | the sheets that were read, with the words of the groups, the doses and the effects |

What was read in the labels is in `lib/label_doses.py`.

## derived/: built by the pipeline

Tables between the stages, as pandas pickles. Each script names in its header what it reads and writes.
