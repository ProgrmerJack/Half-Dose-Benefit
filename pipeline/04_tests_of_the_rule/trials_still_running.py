"""What does the rule foretell for trials that have no results yet, and which result would refute it?

All randomized trials now running or about to start that compare two or more doses of one medicine with a placebo and test half of their
highest dose. All were read; those that do not test doses of a treatment side by side in patients are listed below and left out.

Reads   data/raw/running_trials/; data/derived/highest_dose.pkl and comparisons.pkl
Writes  results/trials_still_running.csv (one line for each lower dose) and trials_still_running_summary.csv
Paper   Main text, Half the dose, most of the benefit; Supplementary Note 4; Supplementary Table 1
"""

import gzip
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, RESULTS, RUNNING
import dose_curves
import forecast_sets
import group_doses
import share_kept

# all trials with half of the highest dose were read (title, groups, main outcome); these do not test doses of a treatment side by side in patients
DROP = {
    "NCT01344200": "measures the amount of the medicine in the body only",
    "NCT03687957": "doses given one after another, placebo in a later part",
    "NCT05303519": "placebo in another part of the trial",
    "NCT07010159": "placebo in another part of the trial",
    "NCT05999383": "laboratory experiment",
    "NCT07878130": "laboratory experiment in volunteers",
    "NCT06842173": "vaccine",
    "NCT07445815": "antibody given to healthy volunteers",
    "NCT07397468": "healthy volunteers",
    "NCT07905105": "doses compared in healthy volunteers",
    "NCT07889505": "doses compared in healthy volunteers",
    "NCT07013591": "length of treatment differs between the doses",
}


def table():
    """one line for each running trial whose groups differ in the dose of one medicine only"""
    o = []
    L = json.load(gzip.open(sorted(RUNNING.glob("running_*.json.gz"))[-1], "rt"))
    for x in L:
        s = x["protocolSection"]
        g = [
            (str(i), a.get("label", ""), a.get("description", "") or "")
            for i, a in enumerate(s.get("armsInterventionsModule", {}).get("armGroups", []))
        ]
        try:
            r, _ = group_doses.read_doses(g)
        except Exception:
            continue
        if not r or not r["P"] or r["back"] == "unmatched":
            continue
        d = sorted({v for v in r["D"].values() if v > 0})
        q = s.get("designModule", {})
        st = s.get("statusModule", {})
        if len(d) > 1:
            o.append(
                (
                    s["identificationModule"]["nctId"],
                    s["identificationModule"].get("briefTitle", ""),
                    "; ".join(s.get("conditionsModule", {}).get("conditions", []))[:150],
                    "/".join(q.get("phases", [])).replace("PHASE", ""),
                    q.get("enrollmentInfo", {}).get("count", 0),
                    st.get("overallStatus", "").replace("_", " ").lower(),
                    st.get("primaryCompletionDateStruct", {}).get("date", ""),
                    r["unit"],
                    [round(v, 6) for v in d],
                    s.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("name", ""),
                )
            )
    return pd.DataFrame(o, columns="nct title condition phase people status main_outcome_complete unit doses sponsor".split()), len(L)


if __name__ == "__main__":
    D, n = table()
    half = D.doses.map(lambda d: any(0.42 <= v / d[-1] < 0.58 for v in d[:-1]))
    R = D[half & ~D.nct.isin(DROP)].sort_values("nct")
    print(
        n,
        "running placebo trials of phase 2 or 3;",
        len(D),
        "with two or more doses of one medicine;",
        int(half.sum()),
        "with half of the highest dose;",
        len(R),
        "kept on reading,",
        int(R.people.sum()),
        "people planned; phase 3:",
        int(R.phase.str.contains("3").sum()),
    )
    assert set(DROP) <= set(D.nct)
    M = pd.read_pickle(DERIVED / "highest_dose.pkl")
    p = dose_curves.mixture(dose_curves.steps(M[M.x >= 0.01]))[0]
    u = np.log(dose_curves.GRID)
    w = np.exp(-0.5 * ((u - p[0]) / np.exp(p[1])) ** 2)
    w /= w.sum()
    span = lambda x, f: (lambda y, i: y[i][np.searchsorted(np.cumsum(w[i]), f)])(
        dose_curves.saturation(x, dose_curves.GRID), np.argsort(dose_curves.saturation(x, dose_curves.GRID))
    )
    K = [
        (np.log(np.sqrt(lo * hi)), share_kept.share(M[(M.x >= lo) & (M.x < hi)])[0])
        for lo, hi in [(0.02, 0.075)] + [(lo, hi) for lo, hi, _ in forecast_sets.BINS]
    ] + [(0.0, 1.0)]
    mean = lambda x: np.interp(np.log(x), *zip(*K))
    o = []  # the averages measured so far, between them a line in the logarithm of the dose
    for r in R.itertuples():
        for d in r.doses[:-1]:
            x = d / r.doses[-1]
            o.append(
                (
                    r.nct,
                    r.title,
                    r.condition,
                    r.phase,
                    r.people,
                    r.status,
                    r.main_outcome_complete,
                    r.sponsor,
                    r.unit,
                    d,
                    r.doses[-1],
                    x,
                    mean(x),
                    span(x, 0.1),
                    span(x, 0.9),
                )
            )
    F = pd.DataFrame(
        o,
        columns="trial title condition phase people_planned status main_outcome_complete sponsor unit lower_dose highest_dose relative_dose foretold_average foretold_low foretold_high".split(),
    )
    F.to_csv(RESULTS / "trials_still_running.csv", index=False, float_format="%.5g")
    Q = M[(M.x >= 0.42) & (M.x < 0.58)]
    P = pd.read_pickle(DERIVED / "comparisons.pkl")
    P = P[(P.x >= 0.42) & (P.x < 0.58)].drop_duplicates("nct")
    c = (P.zt.abs() > 3.3).mean()
    s = share_kept.share(Q)
    G = Q.groupby("nct")[["a", "b"]].sum().values
    r = np.random.default_rng(1)
    k = int(round(c * len(R)))
    f = lambda k: np.percentile([(lambda v: v[0] / v[1])(G[r.integers(0, len(G), k)].sum(0)) for _ in range(8000)], [2.5, 97.5])
    a, b = f(k), f(k // 2)
    print(
        f"half of the highest dose keeps {s[0]:.3f} [{s[1]:.3f}, {s[2]:.3f}] so far; the highest dose clearly works in {c:.2f} of such trials, so about {k} of the running ones; range of their average {a.round(3)}, if only half of them report {b.round(3)}"
    )
    pd.DataFrame(
        [
            ("running placebo trials", n),
            ("two or more doses", len(D)),
            ("half of the highest dose", int(half.sum())),
            ("kept", len(R)),
            ("people planned", int(R.people.sum())),
            ("phase 3", int(R.phase.str.contains("3").sum())),
            ("clear so far", c),
            ("expected clear", k),
            ("foretold", s[0]),
            ("range_lo", a[0]),
            ("range_hi", a[1]),
            ("half report, lo", b[0]),
            ("half report, hi", b[1]),
        ],
        columns=["what", "value"],
    ).to_csv(RESULTS / "trials_still_running_summary.csv", index=False, float_format="%.5f")
    print(
        F[(F.relative_dose >= 0.42) & (F.relative_dose < 0.58)][["foretold_average", "foretold_low", "foretold_high"]]
        .describe()
        .round(3)
        .loc[["mean", "min", "max"]]
        .to_string()
    )
