"""Is the share kept at half the dose the same in every field of medicine and in every kind of trial and medicine?

Fields with fewer than ten trials count under Other. The spread between fields beyond chance comes from the method of moments.

Reads   data/derived/highest_dose.pkl, trials.pkl, effects.pkl and medicines.pkl
Writes  results/fields.csv, subgroups.csv, curves_by_field.csv and weeks_to_main_outcome.txt (quartiles)
Paper   Main text, One pattern, with a limit in cancer; Fig. 3a; Extended Data Table 3; Supplementary Note 10; Supplementary Tables 21 and 35
"""

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, RESULTS
import dose_curves
import share_kept
from medical_fields import FIELDS
from outcome_records import weeks


def curve_of_field(a):
    """the curves behind one field: dose of half-maximal effect relative to the highest dose"""
    n, D = a
    m = dose_curves.mixture(dose_curves.steps(D))[0]
    return n, D.nct.nunique(), np.exp(m[0]), np.exp(np.exp(m[1])), dose_curves.curve(m, [0.5])[0]


if __name__ == "__main__":
    S = pd.read_pickle(DERIVED / "highest_dose.pkl")
    T = pd.read_pickle(DERIVED / "trials.pkl").set_index("nct")
    t = S.nct.map(T.cond + "|" + T.mesh + "|" + T.title).str.lower()
    S["area"] = "Other"
    for n, rx in reversed(FIELDS):
        S.loc[t.str.contains(rx), "area"] = n
    H = S[(S.x >= 0.42) & (S.x < 0.58)]
    c = H.groupby("area").nct.nunique()
    print("fields with fewer than ten trials, counted under Other:", c[c < 10].to_dict())
    S.loc[S.area.isin(c[c < 10].index), "area"] = "Other"
    H = S[(S.x >= 0.42) & (S.x < 0.58)]
    R = []
    for n, D in H.groupby("area"):
        if D.nct.nunique() >= 10:
            f, a, b, k = share_kept.share(D)
            R.append((n, f, a, b, k, (b - a) / 3.92))
    R = pd.DataFrame(R, columns="field half lo hi trials se".split()).sort_values("half")
    assert R.trials.sum() == H.nct.nunique(), "every trial has to stand in one of the rows"
    w = 1 / R.se**2
    mu = (w * R.half).sum() / w.sum()
    Q = (w * (R.half - mu) ** 2).sum()
    tau = max(0, (Q - len(R) + 1) / (w.sum() - (w**2).sum() / w.sum())) ** 0.5
    R.to_csv(RESULTS / "fields.csv", index=False, float_format="%.6f")
    print(R.round(2).to_string(index=False))
    print(f"together {mu:.2f}, true spread between fields {tau:.3f}, Q {Q:.1f} on {len(R) - 1}")
    # kinds of trials and medicines
    D = pd.read_pickle(DERIVED / "medicines.pkl").set_index("nct")
    H = S[(S.x >= 0.42) & (S.x < 0.58)].copy()
    yr = H.nct.map(T.start).str[:4].replace("", "0").astype(int)
    ph = H.nct.map(T.phase)
    ind = H.nct.map(T.industry) == True
    n = H.nct.map(T.n)
    ap = H.nct.map(D.drug).fillna("") != ""
    pro = (
        (H.nct.map(D.drug).fillna("") + " " + H.nct.map(D["first"]).fillna(""))
        .str.lower()
        .str.contains(r"mab\b|cept\b|insulin|tide\b|toxin|poetin|interferon|ase\b", regex=True)
    )
    G = [
        ("Begun before 2008", yr < 2008),
        ("2008 to 2013", (yr >= 2008) & (yr < 2014)),
        ("2014 to 2019", (yr >= 2014) & (yr < 2020)),
        ("2020 or later", yr >= 2020),
        ("Phase 2", ph == "PHASE2"),
        ("Phase 3", ph == "PHASE3"),
        ("Company sponsor", ind),
        ("Other sponsor", ~ind),
        ("Fewer than 200 people", n < 200),
        ("200 to 599", (n >= 200) & (n < 600)),
        ("600 or more", n >= 600),
        ("Medicine approved in the US", ap),
        ("Not approved", ~ap),
        ("Protein or peptide", pro),
        ("Small molecule or other", ~pro),
        ("Two doses tested", H.ndose == 2),
        ("Three", H.ndose == 3),
        ("Four or more", H.ndose >= 4),
        ("Difference as reported by the sponsor", H.route == "reported"),
        ("Difference computed from the groups", H.route == "groups"),
        ("Outcome: share of people", H.scale == "risk difference"),
        ("Outcome: ratio", H.scale == "log ratio"),
        ("Outcome: mean", H.scale.isin(["mean", "difference"])),
    ]
    fr = pd.read_pickle(DERIVED / "effects.pkl").drop_duplicates(["nct", "k"]).set_index(["nct", "k"]).frame
    wk = np.array([weeks(str(fr.get((a, b), ""))) for a, b in zip(H.nct, H.k)])
    G += [
        ("Main outcome within 4 weeks", wk <= 4.5),
        ("After 5 to 13 weeks", (wk > 4.5) & (wk < 13.6)),
        ("After 14 to 26 weeks", (wk >= 13.6) & (wk < 27)),
        ("After more than 26 weeks", wk >= 27),
        ("24 weeks or more", wk >= 23.5),
    ]
    K = pd.DataFrame([(a, *share_kept.share(H[q])) for a, q in G if H[q].nct.nunique() >= 8], columns="group half lo hi trials".split())
    K.to_csv(RESULTS / "subgroups.csv", index=False, float_format="%.3f")
    print("\nkinds of trials and medicines, share kept at half of the top dose")
    print(K.round(2).to_string(index=False))
    from multiprocessing import Pool

    J = [(n, D) for n, D in S[S.x >= 0.01].groupby("area") if D.nct.nunique() >= 30]
    with Pool(4) as p:
        V = pd.DataFrame(p.map(curve_of_field, J), columns="field trials k spread half".split())
    V["times"] = 1 / V.k
    V.to_csv(RESULTS / "curves_by_field.csv", index=False, float_format="%.3f")
    print("\nhighest dose as a multiple of the dose of half-maximal effect, by field")
    print(V.sort_values("times").round(2).to_string(index=False))
    E = pd.read_pickle(DERIVED / "effects.pkl").drop_duplicates(["nct", "k"]).set_index(["nct", "k"]).frame
    u = S.drop_duplicates("nct")
    w = np.array([weeks(str(E.get((a, b), ""))) for a, b in zip(u.nct, u.k)])
    w = w[~np.isnan(w)]
    np.savetxt(RESULTS / "weeks_to_main_outcome.txt", np.percentile(w, [25, 50, 75]))
    print("main outcome after, weeks (quartiles):", np.percentile(w, [25, 50, 75]).round(1), "known for", len(w), "of", len(u))
