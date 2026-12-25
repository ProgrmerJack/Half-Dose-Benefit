# Half the approved dose of medicines keeps four-fifths of their benefit

Code and data for the paper by **Abduxoliq Ashuraliyev** (Independent Researcher, Open Data Initiative, Tashkent, Uzbekistan; ORCID [0009-0003-5482-5526](https://orcid.org/0009-0003-5482-5526)).

**Archive:** Zenodo, doi:[10.5281/zenodo.25635102](https://doi.org/10.5281/zenodo.25635102) (all versions: [10.5281/zenodo.25629679](https://doi.org/10.5281/zenodo.25629679)) · **Code:** [github.com/ProgrmerJack/Half-Dose-Benefit](https://github.com/ProgrmerJack/Half-Dose-Benefit) · **Version:** 1.1.0

How much of a medicine is needed? Many randomized trials give different doses of one medicine beside a placebo, and post their results in a public register. This study reads the doses in all of them and asks what share of the effect of the highest approved dose a lower dose keeps. The main findings, with 95% intervals in brackets:

| Finding | Number |
|---|---|
| Benefit that half of the highest approved dose keeps (150 trials of 75 medicines) | 82% [79, 85] |
| The same in all 236 trials with both doses, whether or not the medicine worked | 82% [79, 85] |
| Extra cases of 20 common side effects that stay at half the dose (224 trials) | 67% [58, 75] |
| Medicines for which half the dose is shown to keep more than half of the effect, as is commonly asked of a new medicine; shown to keep less | 60 of 96; none |
| Of 100 patients, those who reach the goal of treatment on placebo, on half the dose and on the approved dose (68 trials) | 16, 46 and 53 |
| People already well on a medicine who were randomized to stay on the full dose, to halve it or to stop: benefit that half the dose keeps (32 trials, 9,396 people) | 76% [66, 86] |
| Share at half the dose foretold by trials begun before 2014, and found in later trials of other medicines | 82%; 83% [80, 86] |
| Risk of death on lower doses, relative to the highest dose (1,818 trials, 407,574 people) | 0.99 [0.96, 1.03] |
| Cancer: median survival on lower doses, relative to the higher dose | 0.93 [0.89, 0.98] |
| Good done by the second half of a dose if it is given to a second patient instead | 4.5 times [3.7, 5.5] as much |
| Trials now running that can refute the rule: an average below 75% at half the dose would | 181 |

These are averages over randomized comparisons of fixed doses. They are a guide for trials, labels and plans for shortages, and no reason for patients to change a dose without advice.

---

## Quick start

```bash
# 1. download Half-Dose-Benefit-1.1.0.zip from the Zenodo record and unpack it: it holds the code, the records and the results (150 MB)
unzip Half-Dose-Benefit-1.1.0.zip && cd Half-Dose-Benefit-1.1.0

# 2. rebuild every result, table and figure (three to four minutes on 24 cores)
python -m venv .venv && source .venv/bin/activate      # Python 3.14
pip install -r requirements.txt
./run_pipeline.sh
```

The repository on GitHub holds the same files without `data/raw/`; to run a clone, copy `data/raw/` from the archive into it. One further file, the household survey (6.6 MB), may not be passed on; `run_pipeline.sh` downloads it from its publisher (see `data/README.md`).

The run writes over the stored results. With the versions in `requirements.txt` every output is the same afterwards, byte for byte: `git status` shows no change.

| To check | Look at |
|---|---|
| a number in the text | `docs/FINDINGS.md`: every reported number, recomputed, in the words of the paper |
| an Extended Data table | `results/extended_data_tables.md` |
| Supplementary Tables 1 to 19 | `results/supplementary_tables.xlsx` |
| a figure | `figures/output/` |

Every script also runs on its own, for example `python pipeline/05_consequences/half_as_a_new_medicine.py`.

## Terms

| Term | Meaning |
|---|---|
| effect | the difference between a dose and placebo in the main outcome of a trial, reported by the sponsor or computed from the groups |
| share kept | the sum of the effects of the lower dose over trials divided by the sum of those of the reference dose, each effect in standard errors of its trial |
| highest dose tested | the reference in the main set of 865 trials; it need not be approved |
| approved dose | the highest dose that the current US label recommends for lasting treatment of the illness studied |
| clearly works | the effect of the reference dose exceeds 3.3 standard errors |
| half the dose | 0.42 to 0.6 of the approved dose, or 0.42 to 0.58 of the highest dose tested |

## Where to start reading

1. `lib/group_doses.py`: how a program finds out which groups of a trial took different doses of one and the same medicine, and how much.
2. `lib/share_kept.py`: the measure behind nearly all results, in about a hundred lines.
3. `pipeline/02_benefit/approved_dose.py`: the main result, with the label doses in `lib/label_doses.py`.
4. `pipeline/04_tests_of_the_rule/checks.py`: what could break it.
5. `pipeline/05_consequences/half_as_a_new_medicine.py`: half the dose, tested as if it were a new medicine.
6. `pipeline/04_tests_of_the_rule/who_bears_the_loss.py`: does everyone lose a little, or do a few lose everything?
7. `pipeline/04_tests_of_the_rule/already_well.py`: can people who are well on the full dose halve it?

Each script starts with the question it answers, the files it reads and writes, and the place in the paper where the result appears.

## Repository layout

```
├── run_pipeline.sh              runs stages 01 to 06 and the figures, in order
├── paths.py                     every path in one place
├── lib/                         shared modules
│   ├── group_doses.py           the dose of every group of a trial, read from its words
│   ├── outcome_records.py       numbers, measures of safety and times in the register's outcome records
│   ├── share_kept.py            the share of the effect that a lower dose keeps, with its interval
│   ├── dose_curves.py           saturation curves: likelihood of a trial, mixture over trials
│   ├── label_doses.py           highest and lowest recommended dose of 215 medicines, read label by label
│   ├── approved.py              the label dose matched to each trial
│   ├── medicine_names.py        names without salts and forms; dates of approval
│   ├── trial_readings.py        what was found when the trials were read one by one
│   ├── side_effects.py          20 side effects by name; extra people with an event
│   ├── direct_comparison.py     lower against higher dose: pooled risk ratios
│   ├── serious_events.py, medical_fields.py, forecast_sets.py, patient_spread.py, survey_doses.py
│   └── download.py              used by stage 00 only
├── pipeline/
│   ├── 00_fetch_inputs/         downloads (not needed for a rerun; new files go to data/fresh/)
│   ├── 01_read_trials/          doses, effects, adverse events and medicine of every trial; sheets for reading
│   ├── 02_benefit/              share of the benefit kept: highest dose, approved dose, fields, medicines, cancer
│   ├── 03_harm/                 side effects, leaving the trial, deaths and serious adverse events
│   ├── 04_tests_of_the_rule/    second program, checks, forecast, running trials, who bears the loss, people already well
│   ├── 05_consequences/         half as a new medicine, doses people take, strengths and prices
│   └── 06_tables_and_reported_numbers/
├── figures/scripts/             one script per figure; figures/output/ holds each as PDF and PNG
├── results/                     numbers behind the paper, and the supplementary tables
├── data/                        see data/README.md
│   ├── raw/                     records as published (in the archive)
│   ├── readings/                what was read trial by trial
│   └── derived/                 built by the pipeline
└── docs/FINDINGS.md             reported numbers (written by stage 06)
```

## From the code to the paper

Folders are given by their number.

| Paper | Script |
|---|---|
| Abstract, Fig. 1a and c, Extended Data Table 2, Supplementary Tables 5, 7 and 8 (approved dose) | `02/approved_dose.py` |
| Fig. 1b, Supplementary Tables 19 and 28 (of 100 patients) | `02/patients_who_reach_a_goal.py` |
| Fig. 1d, Supplementary Table 30 (forecast) | `04/forecast.py` |
| Fig. 2, Supplementary Tables 2, 18 and 31 (half the dose as a new medicine) | `05/half_as_a_new_medicine.py` |
| Extended Data Table 2, Supplementary Table 6 (highest dose tested) | `02/highest_dose.py` |
| Fig. 3a, Extended Data Table 3, Supplementary Tables 21 and 37 (fields, kinds of trials) | `02/fields_of_medicine.py` |
| Figs. 3b and 6a, Supplementary Table 10 (single medicines) | `02/curve_of_each_medicine.py` |
| Figs. 3a and 4d, Extended Data Table 4, Supplementary Tables 12–15 and 32 (cancer) | `02/cancer.py` |
| Supplementary Table 23 (serious clinical outcomes) | `02/serious_clinical_outcomes.py` |
| Supplementary Tables 11 and 29 (early and late) | `02/early_and_late.py` |
| Extended Data Fig. 2, Supplementary Table 22 (side effects by name) | `03/side_effects_by_name.py` |
| Extended Data Fig. 3 (leaving the trial) | `figures/scripts/ed_fig3_leaving_the_trial.py` |
| Fig. 4a–c, Extended Data Table 5, Supplementary Tables 9 and 34 (deaths, serious adverse events) | `03/deaths_and_serious_events.py` |
| Fig. 5a and b, Extended Data Table 6, Supplementary Tables 16, 17 and 24 (who bears the loss) | `04/who_bears_the_loss.py` |
| Fig. 5c and d, Supplementary Tables 35 and 36 (people already well) | `04/already_well.py` |
| Extended Data Table 1, Supplementary Tables 20 and 38 (checks) | `04/checks.py`, `04/second_program.py`, `04/trials_after_approval.py` |
| Supplementary Table 1 (trials still running) | `04/trials_still_running.py` |
| Fig. 6c, Extended Data Table 7, Supplementary Tables 3, 25 and 39 (doses in use, prices) | `05/doses_people_take.py` |
| Supplementary Table 4 (strengths) | `05/strengths_on_the_market.py` |

## Choices and corrections that affect results

| Choice | Where |
|---|---|
| Groups are doses of one medicine only if their descriptions are identical once amounts and frequencies are taken out; ranges of doses, titration and pooled groups are not used | `lib/group_doses.py`, `read_doses` |
| No trial counts for more than 15 standard errors; both of its effects are scaled together, so that its own ratio stays. A limit on each effect by itself would raise the share | `lib/share_kept.py`, `terms` |
| The main analyses use trials whose reference dose clearly works. The choice looks at that dose alone and makes the share slightly too small, by 1.2 to 1.7 points in simulated trials | `04/checks.py` |
| All 1,005 trials whose highest dose clearly works were read; 140 were left out for a misread dose, an unfair comparison, an outcome that is no benefit, or because they studied healthy volunteers or antibody responses to vaccines | `data/readings/`, `02/highest_dose.py` |
| Where the approved dose does not clearly work, the good direction of the outcome comes from reading its title, never from the result; 20 trials whose main outcome is no benefit are left out | `data/readings/direction.csv`, `02/approved_dose.py` |
| Titles with words such as extension or long-term were read one by one: 49 trials had drawn their own participants by lot and stay in | `lib/share_kept.py`, `OWN` |
| Deaths and side effects are compared only between groups treated side by side: no phase 1, cohorts, panels or parts. Without this rule the ratios are the same | `03/deaths_and_serious_events.py` |
| Trials of people already well were chosen by their design, without their results, and all are used whatever their result; 38 near-misses are listed with the reasons | `data/readings/already_well.csv`, `04/already_well.py` |
| Fields with fewer than ten trials count under Other, so that every trial stands in one row | `02/fields_of_medicine.py` |

## Reproduction

On 25 December 2026 the archive of version 1.1.0 was unpacked into an empty folder and run in a fresh Python environment. All 62 output files, 43 in `results/`, the list of reported numbers and 18 figure files, came out byte for byte as stored.

The download scripts of stage 00 were tried on the same day, one page each: the register then held the same number of trials with results, and its first page the same trials.

Random draws (resampling, simulated patients) use fixed seeds. These runs were not an independent check; `codecheck.yml` lists the outputs for one.

## Citation

> Ashuraliyev, A. Half the approved dose of medicines keeps four-fifths of their benefit (2026).
>
> Data, results and code: Ashuraliyev, A. Half the approved dose of medicines keeps four-fifths of their benefit: data, results and code, version 1.1.0. Zenodo (2026). https://doi.org/10.5281/zenodo.25635102

## Licence

Code: MIT (see `LICENSE`). Results, readings and other data made for this study: CC BY 4.0. Records of third parties keep the terms of their publishers, listed in `data/README.md`.
