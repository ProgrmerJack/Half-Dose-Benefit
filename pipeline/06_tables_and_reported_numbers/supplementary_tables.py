"""Supplementary Tables 1 to 19 as one workbook: every comparison of doses, every reading, every medicine and every trial behind the tests.

Reads   data/derived/; data/readings/; data/raw/labels/; results/; lib/label_doses.py
Writes  results/supplementary_tables.xlsx and supplementary_tables_contents.csv
Paper   Supplementary Tables 1 to 19
"""

import datetime
import gzip
import json
import pathlib
import re
import sys
import zipfile

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, LABELS, READINGS, RESULTS
import direct_comparison
import label_doses
import patient_spread
import share_kept
import trial_readings

SCALE = {
    "difference": "difference",
    "mean": "difference of means",
    "median": "difference of medians",
    "risk difference": "difference of shares of participants",
    "log ratio": "natural logarithm of a ratio",
    "log mean": "difference of natural logarithms",
}
GOAL = {
    "ACR": "American College of Rheumatology response",
    "PASI": "Psoriasis Area and Severity Index",
    "EASI": "Eczema Area and Severity Index",
    "HbA1c": "glycated haemoglobin",
    "weight": "body weight",
    "migraine": "days with migraine",
    "pain": "pain",
}
NOTES = {  # what a reader of the workbook has to know beyond the names of the columns
    "Forecasts": "The share foretold is the average share kept at the same relative dose in past trials; 80% of single medicines are expected within the range.",
    "As a new medicine": "Intervals by Fieller's method, empty where the approved dose does not beat placebo.",
    "Prices": "Strengths bought 20 times or more in the survey and in a ratio of 1.8 to 2.2.",
    "Strengths": "Half is 0.42 to 0.6 of the highest amount, a quarter 0.2 to 0.3, a third to two-thirds 0.32 to 0.68. 2 x 0.5 mg means two tablets or capsules of 0.5 mg.",
    "Comparisons": "Effects are differences from placebo, reported by the sponsor or computed from the values of the groups. The kind of outcome is empty for trials that were not read individually.",
    "Reading": "Kinds of outcome: felt, measured, event; challenge, healthy volunteers or a provocation test; antibody, response to a vaccine.",
    "Approved doses": "Once in 28 days is written as 0.0357 times per day. The lowest amount is given on the same scale as the highest.",
    "Medicines": "From the saturation curve of each medicine, with 95% credible intervals. If no dose of about half or less was tested, the share at half was worked out from the curve.",
    "Early and late": "Effects are differences from placebo in the unit of the outcome; shares of participants are fractions.",
    "Cancer, responses": "Numbers of responses are not whole where the register gives percentages.",
    "Cancer, times": "Progression, time to progression or survival without progression.",
    "Spread": "SD, standard deviation; n, participants.",
    "Goals": "Goals are an improvement by at least so many per cent (weight: a loss) or, for glycated haemoglobin, a value below so many per cent. Shares are fractions of the participants.",
    "Tests passed": "z is positive if the dose did good; beyond 1.96, two-sided P < 0.05.",
    "Goals reached": "Shares are fractions of the participants.",
}
STAMP = datetime.datetime(2026, 12, 25)


def same_bytes(file):
    """writes the workbook again with one fixed time stamp for all its parts, so that a rerun gives the same file"""
    with zipfile.ZipFile(file) as z:
        parts = [(i.filename, z.read(i)) for i in z.infolist()]
    with zipfile.ZipFile(file, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in parts:
            if name == "docProps/core.xml":
                data = re.sub(rb"(<dcterms:modified[^>]*>)[^<]*", rb"\g<1>" + STAMP.strftime("%Y-%m-%dT%H:%M:%SZ").encode(), data)
            i = zipfile.ZipInfo(name, STAMP.timetuple()[:6])
            i.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(i, data)


if __name__ == "__main__":
    rd = lambda n: pd.read_pickle(DERIVED / n)
    lines = lambda name: pd.DataFrame([json.loads(q) for q in open(READINGS / name)])
    T, M, B = rd("trials.pkl").set_index("nct"), rd("highest_dose.pkl"), rd("approved_dose.pkl")
    S = B[B.zt.abs() > 3.3]
    D = rd("medicines.pkl").set_index("nct").drug
    PA = rd("comparisons.pkl")
    v = trial_readings.verdicts().reindex(PA[PA.zt.abs() > 3.3].nct.unique())
    NM = pd.read_csv(RESULTS / "half_as_a_new_medicine.csv").set_index("drug")
    AT = pd.read_csv(RESULTS / "medicines.csv").set_index("medicine")
    RS = pd.read_csv(RESULTS / "trials_still_running_summary.csv").set_index("what").value
    DR = pd.read_csv(READINGS / "direction.csv")
    TR, ID = direct_comparison.titles_that_were_read(), rd("direct_comparison_trials.pkl")
    VC, VK = lines("cancer.jsonl"), lines("cancer_time.jsonl")
    PC, WT, tt, GP = rd("cancer_responses.pkl"), rd("cancer_times.pkl"), rd("tests_passed.pkl"), rd("goals_reached.pkl")
    s1 = []
    for md, E in label_doses.DOSES.items():
        f = LABELS / (re.sub(r"[^a-z0-9]", "_", md) + ".json.gz")
        q = json.load(gzip.open(f, "rt")) if f.exists() else []
        [
            s1.append(
                (
                    md,
                    rx.replace("|", " or ").replace(".*", " ... "),
                    a,
                    {0: "single dose"}.get(x, round(x, 4)),
                    us,
                    ", ".join(z["brand"] for z in q[:4]),
                    "{}-{}-{}".format(q[0]["effective_time"][:4], q[0]["effective_time"][4:6], q[0]["effective_time"][6:]) if q else "",
                    q[0].get("set_id") if q else "",
                )
            )
            for rx, a, x, us in E
            if a is not None
        ]
    keep = "nct reference x dlow dtop unit low ref e se et st scale route kind out".split()
    s3 = pd.concat(
        [
            M.assign(reference="highest dose tested").rename(columns={"top": "ref"})[keep],
            S.assign(reference="approved dose")[keep],
        ]
    )
    s3["scale"] = s3.scale.map(SCALE)
    s3.insert(1, "medicine", s3.nct.map(D).fillna(""))
    s3.insert(2, "condition", s3.nct.map(T.cond).str[:120])
    s4 = v.reset_index().rename(columns={"index": "nct"})[["nct", "dose_ok", "fair", "benefit", "kind", "note"]]
    s4["used"] = s4.nct.isin(M.nct)
    sp = rd("spread.pkl")
    sp = patient_spread.first_outcome(patient_spread.usable(sp[sp.nct.isin(M.nct)]))
    go = rd("easy_and_hard_goals.pkl")
    go = go[(go.z > 3.3) & (go.x >= 0.02) & (go.x < 0.9) & go.nct.isin(M.nct)]
    z = NM.reset_index()
    z["verdict"] = np.where(
        z.zf <= 1.96,
        "approved dose does not beat placebo",
        np.where(z.passes, "half shown to keep more than half of the effect", "not shown either way"),
    )
    BOOK = [
        (
            "Forecasts",
            f"Trials still running on 25 December 2026 that test half of their highest dose ({RS['kept']:.0f} trials, one line for each lower dose): share of the effect of the highest dose foretold on average, and range of single medicines",
            pd.read_csv(RESULTS / "trials_still_running.csv")
            .round(4)
            .rename(columns=lambda c: c.replace("_", " "))
            .rename(
                columns={
                    "people planned": "participants planned",
                    "foretold average": "share foretold, average",
                    "foretold low": "range of single medicines, 10%",
                    "foretold high": "range of single medicines, 90%",
                }
            ),
        ),
        (
            "As a new medicine",
            f"Half the approved dose tested as if it were a new medicine, {len(NM)} medicines, all trials of a medicine together",
            z[["drug", "trials", "zf", "zh", "share", "lo", "hi", "verdict"]]
            .round(3)
            .rename(
                columns=dict(
                    drug="medicine",
                    zf="z, approved dose against placebo",
                    zh="z, half against placebo",
                    share="share of the effect kept by half",
                    lo="95% interval, from",
                    hi="95% interval, to",
                )
            ),
        ),
        (
            "Prices",
            "Median price of a tablet or capsule of half and of full strength of the same product, all payments together, United States, 2024",
            pd.read_csv(RESULTS / "price_pairs.csv").rename(
                columns=dict(
                    half_strength="half strength, mg",
                    strength="full strength, mg",
                    bought_half="purchases, half",
                    bought="purchases, full",
                    price_half="median price, half, US$",
                    price="median price, full, US$",
                    ratio="price of half over full",
                )
            ),
        ),
        (
            "Strengths",
            "Tablets and capsules on the US market: strengths that give half or a quarter of the highest approved dose",
            pd.read_csv(RESULTS / "strengths_on_the_market.csv")
            .fillna("")
            .rename(
                columns=dict(
                    highest_amount="highest amount per time, mg",
                    times_per_day="times per day",
                    strengths_mg="strengths on the market, mg",
                    half="half of the highest amount from",
                    quarter="a quarter of it from",
                    third_to_two_thirds="a third to two-thirds of it from",
                )
            ),
        ),
        (
            "Comparisons",
            "Every comparison of doses in the main analyses: effect over placebo and standard error, first with the highest dose tested and then with the approved dose as reference",
            s3.round(5).rename(
                columns=dict(
                    nct="trial",
                    x="relative dose",
                    dlow="dose",
                    dtop="reference dose",
                    low="group with the dose",
                    ref="group with the reference dose",
                    e="effect of the dose",
                    se="its standard error",
                    et="effect of the reference dose",
                    st="standard error, reference dose",
                    scale="scale of the effects",
                    route="effects from (reported or groups)",
                    kind="kind of outcome",
                    out="outcome",
                )
            ),
        ),
        (
            "Reading",
            "Reading of the 1,005 trials in which the highest dose clearly worked",
            s4.rename(
                columns=dict(
                    nct="trial",
                    dose_ok="dose ratio right",
                    fair="differs in dose only",
                    benefit="outcome is a benefit",
                    kind="kind of outcome",
                    used="used in main set",
                )
            ),
        ),
        (
            "Approved doses",
            f"Highest and lowest dose recommended on the US label for lasting treatment, {len(label_doses.DOSES)} medicines",
            pd.DataFrame(
                s1,
                columns=[
                    "medicine",
                    "words in illness, title or group",
                    "highest amount per time (mg, units or %)",
                    "times per day",
                    "lowest recommended amount",
                    "brands read",
                    "label date",
                    "label set id (openFDA)",
                ],
            ),
        ),
        (
            "Directions",
            "Direction of the main outcome, read for the trials in which the approved dose did not clearly work",
            DR.assign(better=DR.better.map({1: "more is better", -1: "less is better", 0: "no benefit or misread, left out"})).rename(
                columns=dict(nct="trial", better="reading")
            ),
        ),
        (
            "Titles read",
            "Reading of the trials whose title speaks of long-term treatment, extension or escalation",
            pd.DataFrame(
                [(n, ID.title[n], n in share_kept.OWN) for n in sorted(TR)],
                columns=["trial", "title", "drew its own participants by lot to doses given at the same time (used)"],
            ),
        ),
        (
            "Medicines",
            f"Share of the benefit of the highest approved dose kept at half, a quarter and twice that dose, {len(AT)} medicines",
            AT.reset_index()
            .round(3)
            .rename(
                columns=dict(
                    half="share kept at half the dose",
                    half_lo="half, 95% interval, from",
                    half_hi="half, 95% interval, to",
                    quarter="share kept at a quarter",
                    quarter_lo="a quarter, 95% interval, from",
                    quarter_hi="a quarter, 95% interval, to",
                    double="effect of twice the dose",
                    double_lo="twice, 95% interval, from",
                    double_hi="twice, 95% interval, to",
                    lower_dose_tested="about half of the dose or less was tested",
                )
            ),
        ),
        (
            "Early and late",
            "The same benefit early and late in the same trial, half the dose",
            rd("early_and_late.pkl")
            .round(3)
            .rename(
                columns=dict(
                    nct="trial",
                    k="number of the outcome",
                    out="outcome",
                    early="first time, weeks",
                    late="last time, weeks",
                    eh1="effect, half, first",
                    sh1="standard error, half, first",
                    et1="effect, full, first",
                    st1="standard error, full, first",
                    eh2="effect, half, last",
                    sh2="standard error, half, last",
                    et2="effect, full, last",
                    st2="standard error, full, last",
                )
            ),
        ),
        (
            "Cancer, reading",
            f"Reading of {len(VC)} candidate trials in cancer",
            VC.assign(
                k=VC.k.map(lambda v: "" if v != v else int(v) + 1),
                cls=VC.cls.map(lambda v: "; ".join(v) if isinstance(v, list) else ""),
                kind=VC.kind.replace("add-on", "added"),
            )[["nct", "use", "why", "kind", "k", "cls"]].rename(
                columns=dict(
                    nct="trial",
                    use="kept",
                    why="reason for leaving out",
                    kind="medicine alone or added to other treatment",
                    k="number of the outcome in the record",
                    cls="classes counted as response (empty: all)",
                )
            ),
        ),
        (
            "Cancer, responses",
            "Responses by dose in the cancer trials kept",
            PC.assign(kind=PC.kind.replace("add-on", "added"))
            .round(3)
            .rename(
                columns=dict(
                    nct="trial",
                    x="relative dose",
                    el="responses, lower dose",
                    nl="patients, lower dose",
                    et="responses, higher dose",
                    nt="patients, higher dose",
                    low="lower dose",
                    top="higher dose",
                    out="outcome",
                    kind="medicine alone or added",
                )
            ),
        ),
        (
            "Cancer, times",
            "Cancer: median time without progression and median survival by dose (months or as reported; empty, median not reached)",
            WT.assign(
                kind=WT.kind.replace("add-on", "added"),
                unit=WT.unit.str.lower().replace({"month": "months", "time (in months)": "months"}),
            )
            .round(3)
            .rename(
                columns=dict(
                    nct="trial",
                    kind="medicine alone or added",
                    what="time",
                    x="relative dose",
                    low_median="median, lower dose",
                    low_n="patients, lower dose",
                    top_median="median, higher dose",
                    top_n="patients, higher dose",
                    low="lower dose",
                    top="higher dose",
                    out="outcome",
                )
            ),
        ),
        (
            "Cancer, times, reading",
            f"Reading of {len(VK)} further cancer trials that report such times",
            VK.assign(kind=VK.kind.replace("add-on", "added")).rename(
                columns=dict(nct="trial", use="kept", kind="medicine alone or added", why="reason for leaving out")
            ),
        ),
        (
            "Spread",
            "Means and standard deviations by dose, one outcome for each trial",
            sp[["nct", "out", "x", "m0", "s0", "n0", "mh", "sh", "nh", "m1", "s1", "n1"]]
            .round({"x": 4})
            .rename(
                columns=dict(
                    nct="trial",
                    out="outcome",
                    x="relative dose",
                    m0="mean, placebo",
                    s0="SD, placebo",
                    n0="n, placebo",
                    mh="mean, lower dose",
                    sh="SD, lower dose",
                    nh="n, lower dose",
                    m1="mean, full dose",
                    s1="SD, full dose",
                    n1="n, full dose",
                )
            ),
        ),
        (
            "Goals",
            "Patients who reach the easiest and the hardest goal of a scale, by dose (shares of patients)",
            go.assign(fam=go.fam.map(GOAL))[["nct", "fam", "weeks", "easy", "hard", "x", "e0", "eh", "e1", "h0", "hh", "h1"]]
            .round(4)
            .rename(
                columns=dict(
                    nct="trial",
                    fam="scale",
                    easy="easiest goal",
                    hard="hardest goal",
                    x="relative dose",
                    e0="easiest, placebo",
                    eh="easiest, lower dose",
                    e1="easiest, full dose",
                    h0="hardest, placebo",
                    hh="hardest, lower dose",
                    h1="hardest, full dose",
                )
            ),
        ),
        (
            "Tests passed",
            "Approved dose and half of it against placebo and against each other, all trials with both",
            tt.assign(phase=tt.phase.str.replace("PHASE", ""))[
                ["nct", "drug", "phase", "x", "out", "good", "e", "se", "et", "st", "zh", "zf", "zd"]
            ]
            .round(4)
            .rename(
                columns=dict(
                    nct="trial",
                    drug="medicine",
                    x="relative dose",
                    out="outcome",
                    good="more of the outcome is better (1) or worse (-1)",
                    e="effect, half",
                    se="standard error, half",
                    et="effect, approved dose",
                    st="standard error, approved dose",
                    zh="z, half against placebo",
                    zf="z, approved dose against placebo",
                    zd="z, approved dose against half",
                )
            ),
        ),
        (
            "Goals reached",
            "Share of patients who reach the goal of treatment on placebo, half the approved dose and the approved dose",
            GP[["nct", "drug", "out", "p0", "ph", "pf", "n0", "nh", "nf"]]
            .round(4)
            .rename(
                columns=dict(
                    nct="trial",
                    drug="medicine",
                    out="outcome",
                    p0="reached, placebo",
                    ph="reached, half",
                    pf="reached, approved dose",
                    n0="n, placebo",
                    nh="n, half",
                    nf="n, approved dose",
                )
            ),
        ),
    ]
    pd.DataFrame(
        [(i, n, d, NOTES.get(n, ""), len(q), "; ".join(map(str, q.columns))) for i, (n, d, q) in enumerate(BOOK, 1)],
        columns="number name content notes rows columns".split(),
    ).to_csv(RESULTS / "supplementary_tables_contents.csv", index=False)
    assert set(NOTES) <= {n for n, *_ in BOOK} and not [c for *_, q in BOOK for c in q.columns if "_" in str(c)]
    file = RESULTS / "supplementary_tables.xlsx"
    with pd.ExcelWriter(file, engine="openpyxl") as wr:
        pd.DataFrame(
            [(f"Supplementary Table {i}", f"{i} {n}", d, NOTES.get(n, ""), len(q)) for i, (n, d, q) in enumerate(BOOK, 1)],
            columns=["Table", "Sheet", "Content", "Notes", "Rows"],
        ).to_excel(wr, sheet_name="Contents", index=False)
        for i, (n, _, q) in enumerate(BOOK, 1):
            q.to_excel(wr, sheet_name=f"{i} {n}", index=False)
        for name, ws in wr.sheets.items():
            ws.freeze_panes = "A2"
            for c in ws.columns:
                longest = max(len(str(x.value or "")) for x in c[1:200])
                ws.column_dimensions[c[0].column_letter].width = min(60, max(12, longest + 2, len(str(c[0].value)) / 3 + 4))
                for x in c:
                    x.font = Font(name="Arial", size=10, bold=x.row == 1)
                    x.alignment = Alignment(vertical="top", wrap_text=x.row == 1 or name == "Contents")
                c[0].fill = PatternFill("solid", start_color="E8EEF7")
        wr.book.properties.creator = "Abduxoliq Ashuraliyev"
        wr.book.properties.created = wr.book.properties.modified = STAMP
        wr.book.properties.title = "Supplementary Tables 1 to 19: Half the approved dose of medicines keeps four-fifths of their benefit"
    same_bytes(file)
    print("supplementary_tables.xlsx written:", len(BOOK), "tables,", sum(len(q) for *_, q in BOOK), "rows")
