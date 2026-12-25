#!/usr/bin/env bash
# Rebuilds every result, table and figure of the paper from the files in data/. Takes three to four minutes on 24 cores.
# Stage 00 (downloads) is not run, except for one file that may not be passed on: the household survey comes from its publisher.
# Scripts that do not depend on each other run side by side; set JOBS=1 to run them one by one.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python}
JOBS=${JOBS:-5}

# stop here rather than halfway, with some of the stored results already replaced
[ $# -eq 0 ] || { echo "usage: [PYTHON=path] [JOBS=n] ./run_pipeline.sh"; exit 2; }
"$PYTHON" -c '
import importlib.util, sys
missing = [name for name in ("matplotlib", "numpy", "openpyxl", "pandas", "scipy") if importlib.util.find_spec(name) is None]
sys.exit("install requirements.txt first; missing: " + ", ".join(missing) if missing else 0)'
[ -f data/raw/register/p000.json.gz ] || { echo "data/raw is empty: see data/README.md"; exit 1; }
[ -f data/raw/household_survey/h254adta.zip ] || "$PYTHON" pipeline/00_fetch_inputs/household_survey.py

run() {      # run FOLDER SCRIPT...: waits for all, and stops if one of them fails
  local folder=$1; shift
  echo "== $folder: $*"
  printf "$folder/%s.py\n" "$@" | xargs -P "$JOBS" -I{} "$PYTHON" -W ignore {}
}

run pipeline/01_read_trials read_trials read_adverse_events
run pipeline/01_read_trials name_medicines compare_doses                              # need read_trials

run pipeline/02_benefit highest_dose approved_dose serious_clinical_outcomes curves_of_all_trials cancer
run pipeline/02_benefit fields_of_medicine curve_of_each_medicine patients_who_reach_a_goal early_and_late   # need the first two

run pipeline/03_harm side_effects_by_name people_with_events deaths_and_serious_events
run pipeline/03_harm benefit_against_harm                                             # needs side_effects_by_name

run pipeline/04_tests_of_the_rule second_program checks trials_after_approval forecast trials_still_running who_bears_the_loss already_well

run pipeline/05_consequences half_as_a_new_medicine doses_people_take strengths_on_the_market

run pipeline/06_tables_and_reported_numbers reported_numbers supplementary_tables

run figures/scripts fig1_half_the_dose fig2_as_a_new_medicine fig3_fields_and_medicines fig4_deaths_and_serious_events \
                    fig5_who_bears_the_loss fig6_curves_supply_and_use ed_fig1_flow_of_trials ed_fig2_side_effects ed_fig3_leaving_the_trial
echo "done: results/, docs/FINDINGS.md and figures/output/"
