"""Do more people die, or have serious adverse events, on lower doses? Every randomized trial that gave two or more doses of one medicine side
by side, with or without a placebo group.

Risks are compared within each trial and pooled (Mantel and Haenszel). By dose, length of the trial and illness; as a test of
non-inferiority; and against placebo in the same trials.

Reads   data/raw/register/ and register_noplacebo/; data/derived/harms.pkl
Writes  data/derived/direct_comparison.pkl and direct_comparison_trials.pkl; results/deaths_and_serious_events.csv, deaths_margin.csv and
        deaths_against_placebo.csv
Paper   Abstract; Main text, No rise in deaths outside cancer; Fig. 4a to c; Extended Data Table 5; Supplementary Note 9; Supplementary
        Tables 9 and 34
"""

import collections
import gzip
import json
import pathlib
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, REGISTER, REGISTER_NO_PLACEBO, RESULTS
import outcome_records
import share_kept
from direct_comparison import LEFT_OUT, STEPWISE, as_text, read_doses_with_or_without_placebo, risk_ratio
from outcome_records import weeks

rng = np.random.default_rng(12)


def page(p):
    o = []
    pl = p.parent != REGISTER_NO_PLACEBO
    I = []
    for x in json.load(gzip.open(p, "rt")):
        n = x["protocolSection"]["identificationModule"]["nctId"]
        ps = x["protocolSection"]
        I.append(
            (
                n,
                "/".join(ps.get("designModule", {}).get("phases", [])),
                "|".join(ps.get("conditionsModule", {}).get("conditions", []))
                + "|"
                + "|".join(m["term"] for m in x.get("derivedSection", {}).get("conditionBrowseModule", {}).get("meshes", [])),
                ps["identificationModule"].get("briefTitle", ""),
                ps.get("designModule", {}).get("designInfo", {}).get("interventionModel", ""),
                x.get("resultsSection", {}).get("adverseEventsModule", {}).get("timeFrame") or "",
                next(
                    (
                        q.get("timeFrame") or ""
                        for q in x.get("resultsSection", {}).get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])
                        if q.get("type") == "PRIMARY"
                    ),
                    "",
                ),
            )
        )
        rs = x.get("resultsSection", {})
        ev = rs.get("adverseEventsModule", {}).get("eventGroups", [])
        r = read_doses_with_or_without_placebo([(g["id"], g.get("title", ""), g.get("description", "")) for g in ev])
        if r and r["back"] != "unmatched":
            q = {g["id"]: g for g in ev}
            for lab, a, b in (
                ("death", "deathsNumAffected", "deathsNumAtRisk"),
                ("serious event", "seriousNumAffected", "seriousNumAtRisk"),
                ("any event", "otherNumAffected", "otherNumAtRisk"),
            ):
                for i, d in r["D"].items():
                    e, k = q[i].get(a), q[i].get(b)
                    if e is not None and k and e <= k:
                        o.append((n, pl, lab, d, e, k, q[i].get("title", "")[:70]))
        pf = rs.get("participantFlowModule", {})
        r = read_doses_with_or_without_placebo([(g["id"], g.get("title", ""), g.get("description", "")) for g in pf.get("groups", [])])
        if r and r["back"] != "unmatched":
            name = {g["id"]: g.get("title", "")[:70] for g in pf["groups"]}
            for pe in pf.get("periods", []):
                S = {
                    a["groupId"]: outcome_records.num(a.get("numSubjects"))
                    for m in pe.get("milestones", [])
                    if m.get("type") == "STARTED"
                    for a in m.get("achievements", [])
                }
                ids = [i for i in r["D"] if S.get(i)]
                if len(ids) < 2 or not pe.get("dropWithdraws"):
                    continue
                c = collections.Counter()
                for w in pe["dropWithdraws"]:
                    for a in w.get("reasons", []):
                        c[a["groupId"]] += outcome_records.num(a.get("numSubjects")) or 0
                for i in ids:
                    if c[i] <= S[i]:
                        o.append((n, pl, "left the trial", r["D"][i], c[i], S[i], name[i]))
                break
    return o, I


def pairs(E):
    L = []
    for n, D in E.groupby("nct"):
        d = D.groupby("dose", as_index=False).first()
        if len(d) < 2:
            continue
        t = d.iloc[-1]
        [
            L.append((n, t.pl, r.dose / t.dose, r.e, r.n, t.e, t.n, r.arm, t.arm))
            for r in d.iloc[:-1].itertuples()
            if 1 / 3 <= r.n / t.n <= 3
        ]  # groups of very unequal size were seldom drawn by lot at the same time
    return pd.DataFrame(L, columns="nct pl x el nl et nt low top".split())


ILL = [
    ("cancer", r"cancer|carcin|tumou?r|leuk|lymphom|myelom|neoplas|sarcom|melanom"),
    ("heart and vessels", r"heart|cardi|coronary|myocard|atrial|stroke|angina|thrombo|embol|vascular|arter|infarct|hypertens(?!.*pulm)"),
    ("lungs", r"asthma|copd|chronic obstructive|pulmonary|bronch|cystic fib|respiratory"),
    ("infections", r"infect|hiv|hepatitis|influenza|covid|sars|malaria|virus|bacter|sepsis|septic|pneumonia|tubercul"),
    ("diabetes, weight, blood fats", r"diabet|obes|overweight|cholest|lipid"),
    ("brain, nerves, mind", r"alzheim|dement|parkins|epilep|sclerosis|schizo|depress|bipolar|psychos|huntington|migraine|insomn|pain"),
    ("joints, skin, gut", r"arthrit|psoria|spondyl|colitis|crohn|dermat|lupus|gout"),
]


def illness(I):
    """one illness for each trial: the first group whose words stand in the condition or the title"""
    t = (I.cond + "|" + I.title).str.lower()
    o = pd.Series("other illnesses", I.index)
    for n, rx in reversed(ILL):
        o[t.str.contains(rx)] = n
    return o


def length(I):
    """weeks over which adverse events were counted, else the time of the main outcome"""
    a = I.ae.map(weeks)
    return a.where(a.notna(), I.main.map(weeks))


def margin(P, k=20000):
    """difference in risk per 1,000 people with its range; share of the samples in which lower doses raise the risk by 5 % or more"""
    m = P.groupby("nct").x.transform("size")
    N = P.nl + P.nt
    G = (
        pd.DataFrame(dict(n=P.nct.values, a=(P.el * P.nt / N / m).values, b=(P.et * P.nl / N / m).values, w=(P.nl * P.nt / N / m).values))
        .groupby("n")
        .sum()
        .values
    )
    J = np.random.default_rng(7)
    B = np.concatenate([G[J.integers(0, len(G), (500, len(G)))].sum(1) for _ in range(k // 500)])
    g = G.sum(0)
    return [
        ("difference per 1,000 people", 1000 * (g[0] - g[1]) / g[2], *np.percentile(1000 * (B[:, 0] - B[:, 1]) / B[:, 2], [2.5, 97.5])),
        ("risk per 1,000 people on the higher dose", 1000 * g[1] / g[2], np.nan, np.nan),
    ] + [(f"p, increase of {100 * (q - 1):.0f} % or more", (B[:, 0] / B[:, 1] >= q).mean(), np.nan, np.nan) for q in (1.05, 1.1)]


def placebo(L):
    """deaths on the highest and on lower doses against placebo in the same trials"""
    Q = pd.read_pickle(DERIVED / "harms.pkl")
    q = Q[(Q.what == "death") & Q.nct.isin(share_kept.side_by_side()) & (Q.back != "unmatched") & (Q.n1 >= 10) & (Q.n0 >= 10)].copy()
    q["x"] = q.dose / q.groupby("nct").dose.transform("max")
    q = q[q.groupby("nct").dose.transform("nunique") >= 2]
    w = q.nct.map(L)
    o = []
    for n, m in (("all trials", q.x > 0), ("over a year", w > 53)):
        for d, k in (("highest dose", q.x == 1), ("lower doses", q.x < 0.9)):
            P = q[m & k]
            z = P.groupby("nct").x.transform("size")
            N = P.n1 + P.n0
            G = pd.DataFrame(dict(n=P.nct.values, a=(P.e1 * P.n0 / N / z).values, b=(P.e0 * P.n1 / N / z).values)).groupby("n").sum().values
            B = G[np.random.default_rng(3).integers(0, len(G), (4000, len(G)))].sum(1)
            g = G.sum(0)
            o.append(
                (
                    n,
                    d,
                    g[0] / g[1],
                    *np.percentile(B[:, 0] / B[:, 1], [2.5, 97.5]),
                    len(G),
                    int(P.e1.sum()),
                    int(P.drop_duplicates("nct").e0.sum()),
                )
            )
    return pd.DataFrame(o, columns="trials_of dose ratio lo hi trials deaths deaths_placebo".split())


def report(E, I):
    ROW = []
    print(E.groupby("pl").nct.nunique().to_dict(), "trials (with placebo: True); treated side by side:", E[E.fair].nct.nunique())
    EVERY = E[(E.n >= 10) & ~E.nct.isin(LEFT_OUT)]
    E = E[(E.n >= 10) & E.fair]
    cancer = I.cond.str.contains(r"cancer|carcin|tumou?r|leuk|lymphom|myelom|neoplas|sarcom|melanom", case=False, regex=True)
    for w in ("death", "serious event", "any event", "left the trial"):
        P = pairs(E[E.what == w])
        P = P[(P.x < 0.9) & (P.x >= 0.02)]
        print("\n" + w.upper() + ", lower against higher dose")
        for lo, hi, n in (
            (0.02, 0.15, "a tenth or less"),
            (0.15, 0.3, "a sixth to a quarter"),
            (0.3, 0.42, "a third"),
            (0.42, 0.58, "a half"),
            (0.58, 0.9, "0.6 to 0.9"),
            (0.02, 0.6, "all of a half or less"),
            (0.02, 0.9, "all"),
        ):
            q = P[(P.x >= lo) & (P.x < hi)]
            r = risk_ratio(q, rng)
            print(f"   {n:26s}{as_text(r)}")
            ROW.append((w, n, *(r or [np.nan] * 6)))
        risk = (P.et + P.el) / (P.nt + P.nl)
        c = P.nct.map(cancer) == True
        for n, q in (("with a placebo group", P.pl), ("without", ~P.pl), ("cancer", c), ("not cancer", ~c)) + (
            (
                ("5 % or more died", risk >= 0.05),
                ("1 to 5 % died", (risk >= 0.01) & (risk < 0.05)),
                ("not cancer, 5 % or more died", (risk >= 0.05) & ~c),
            )
            if w == "death"
            else ()
        ):
            r = risk_ratio(P[q], rng)
            print(f"   {n:26s}{as_text(r)}")
            ROW.append((w, n, *(r or [np.nan] * 6)))
    L = length(I)
    il = illness(I)
    X = []
    for w in ("death", "serious event"):
        P = pairs(E[E.what == w])
        P = P[(P.x < 0.9) & (P.x >= 0.02)]
        l = P.nct.map(L)
        g = P.nct.map(il)
        print("\n" + w.upper() + " by length of the trial and by illness")
        for n, m in [
            ("up to half a year", l <= 27),
            ("half a year to a year", (l > 27) & (l <= 53)),
            ("over a year", l > 53),
            ("over two years", l > 105),
        ] + [(n, g == n) for n in [i for i, _ in ILL[1:]] + ["other illnesses"]]:
            r = risk_ratio(P[m], rng)
            print(f"   {n:30s}{as_text(r)}")
            ROW.append((w, n, *(r or [np.nan] * 6)))
        X += [(w, *v) for v in margin(P)]
    X = pd.DataFrame(X, columns="what value est lo hi".split())
    X.to_csv(RESULTS / "deaths_margin.csv", index=False, float_format="%.6f")
    print(X.round(4).to_string(index=False))
    Z = placebo(L)
    Z.to_csv(RESULTS / "deaths_against_placebo.csv", index=False, float_format="%.4f")
    print("\ndeaths against placebo in the same trials")
    print(Z.round(3).to_string(index=False))
    print("\nNO RULE ON PHASE, NAMES OR TITLES: every trial with two or more doses")
    for w in ("death", "serious event"):
        P = pairs(EVERY[EVERY.what == w])
        P = P[(P.x < 0.9) & (P.x >= 0.02)]
        r = risk_ratio(P, rng)
        print(f"   {w:26s}{as_text(r)}")
        ROW.append((w, "every trial", *(r or [np.nan] * 6)))
    pd.DataFrame(ROW, columns="what group ratio lo hi trials events people".split()).to_csv(
        RESULTS / "deaths_and_serious_events.csv", index=False, float_format="%.4f"
    )


if __name__ == "__main__":
    F = sorted(REGISTER.glob("p*.json.gz")) + sorted(REGISTER_NO_PLACEBO.glob("p*.json.gz"))
    with Pool(8) as p:
        O = list(p.imap(page, F))
    E = pd.DataFrame([r for o, _ in O for r in o], columns="nct pl what dose e n arm".split())
    I = (
        pd.DataFrame([r for _, i in O for r in i], columns="nct phase cond title design ae main".split())
        .drop_duplicates("nct")
        .set_index("nct")
    )
    E["fair"] = (
        E.nct.map(I.phase).str.contains("PHASE2|PHASE3|PHASE4|^$|NA", regex=True)
        & ~E.nct.isin(E[E.arm.str.contains(STEPWISE)].nct)
        & (~E.nct.map(I.title).str.contains(share_kept.LONG, regex=True).fillna(False) | E.nct.isin(share_kept.OWN))
        & ~E.nct.isin(LEFT_OUT)
    )  # groups treated one after another are left out: phase 1, cohorts, panels, parts, extension studies
    E.to_pickle(DERIVED / "direct_comparison.pkl")
    I.to_pickle(DERIVED / "direct_comparison_trials.pkl")
    report(E, I)
