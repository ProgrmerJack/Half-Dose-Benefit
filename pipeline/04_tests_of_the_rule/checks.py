"""Could something else than the dose make the main result? Tests that could break it.

Outcomes near their ceiling, wide ranges of doses, dose groups that were registered but not reported, a conventional meta-analysis, the
exact dose of the label, titration, loading doses, rescue treatment, each single medicine left out, simulated trials with a known
answer, curves of other steepness, benefit against side effects in the same trials, and serious outcomes at the approved dose.

Reads   data/derived/highest_dose.pkl, approved_dose.pkl, approved_dose_side_effects.pkl, side_effects.pkl, comparisons.pkl, effects.pkl
        and medicines.pkl; data/raw/register/
Writes  results/checks.csv, conventional_meta_analysis.csv, simulated_trials.csv, steepness_of_curves.csv and unreported_dose_groups.csv
Paper   Methods, Checks; Extended Data Table 1; Supplementary Note 1; Supplementary Tables 20 and 38
"""

import gzip
import json
import pathlib
import re
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, REGISTER, RESULTS
import approved
import dose_curves
import group_doses
import serious_events
import share_kept

rng = np.random.default_rng(11)


def arms(p):
    o = []
    for x in json.load(gzip.open(p, "rt")):
        n = x["protocolSection"]["identificationModule"]["nctId"]
        g = [
            (str(i), a.get("label", ""), a.get("description", ""))
            for i, a in enumerate(x["protocolSection"].get("armsInterventionsModule", {}).get("armGroups", []))
        ]
        r, _ = group_doses.read_doses(g)
        o.append((n, sorted(r["D"].values()) if r else None))
    return o


def steep(h):
    """the mixture of saturation curves with one common steepness h (Hill exponent) instead of 1: log likelihood, share kept at half"""
    from scipy.optimize import minimize

    M = pd.read_pickle(DERIVED / "highest_dose.pkl")
    f = lambda x, k: x**h * (1 + k**h) / (x**h + k**h)
    Q = np.array(
        [
            [dose_curves.gls(x, y, V, f(x, k))[0] for k in dose_curves.GRID]
            for _, x, y, V in dose_curves.steps(M[(M.x >= 0.01) & (M.x < 0.9)])
        ]
    )
    u = np.log(dose_curves.GRID)
    w = lambda p: (lambda v: v / v.sum())(np.exp(-0.5 * ((u - p[0]) / np.exp(p[1])) ** 2))
    r = minimize(
        lambda p: -np.sum(np.log((np.exp(Q - Q.max(1, keepdims=True)) * w(p)).sum(1)) + Q.max(1)), [np.log(0.3), 0.3], method="Nelder-Mead"
    )
    return h, -r.fun, (w(r.x) * f(0.5, dose_curves.GRID)).sum()


def pooled(r, v):
    """random-effects mean of ratios r with variances v (DerSimonian and Laird)"""
    w = 1 / v
    m = (w * r).sum() / w.sum()
    t = max(0, ((w * (r - m) ** 2).sum() - len(r) + 1) / (w.sum() - (w**2).sum() / w.sum()))
    w = 1 / (v + t)
    m = (w * r).sum() / w.sum()
    s = w.sum() ** -0.5
    return m, m - 1.96 * s, m + 1.96 * s, t**0.5, len(r)


def words(p):
    """all words on groups and medicines of a trial, and on its main outcome"""
    o = []
    for x in json.load(gzip.open(p, "rt")):
        a = x["protocolSection"].get("armsInterventionsModule", {})
        m = x["resultsSection"].get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])
        t = (
            [(g.get("label") or "") + " " + (g.get("description") or "") for g in a.get("armGroups", [])]
            + [(g.get("name") or "") + " " + (g.get("description") or "") for g in a.get("interventions", [])]
            + [(g.get("title") or "") + " " + (g.get("description") or "") for q in m[:3] for g in q.get("groups", [])]
        )
        o.append(
            (
                x["protocolSection"]["identificationModule"]["nctId"],
                " ".join(t),
                " ".join((q.get("title") or "") + " " + (q.get("description") or "") for q in m if q.get("type") == "PRIMARY"),
            )
        )
    return o


def matching():
    """the main number when the dose is exactly that of the label, without titration, loading doses or rescue treatment, without any one medicine, and when half the dose is the same amount given half as often"""
    B = pd.read_pickle(DERIVED / "approved_dose.pkl")
    B = B[(B.zt.abs() > 3.3) & (B.x >= 0.42) & (B.x < 0.6)].copy()
    M = pd.read_pickle(DERIVED / "highest_dose.pkl")
    M = M[(M.x >= 0.42) & (M.x < 0.58)].copy()
    L = approved.approved_doses()
    E = pd.read_pickle(DERIVED / "effects.pkl")
    e = E[E.type == "PRIMARY"].drop_duplicates(["nct", "arm"]).set_index(["nct", "arm"])
    q = np.array([np.log(e.dose[(n, r)] / approved.on_scale_of_trial(L, n, e.freq[(n, r)], e.unit[(n, r)])) for n, r in zip(B.nct, B.ref)])
    m = B.nct.map(pd.read_pickle(DERIVED / "medicines.pkl").set_index("nct").drug)
    with Pool(8) as p:
        W = {n: (a, b) for K in p.imap(words, sorted(REGISTER.glob("p*.json.gz"))) for n, a, b in K}
    has = lambda d, rx, i=0: d.nct.map(lambda n: bool(re.search(rx, " ".join(W[n][: i + 1]), re.I)))
    ti, lo, rs = (
        r"titrat|escalat|step(?:ped)?[- ]?up|increas(?:ed|ing) (?:to|dose)|starting dose",
        r"loading|initial dose|induction|followed by",
        r"rescue|last observation|locf|non-?responder|imput",
    )
    am = lambda s: [float(a.replace(",", "")) for a in re.findall(r"(\d[\d,]*\.?\d*)\s*(?:mg|mcg|µg|μg|ug|units?|iu)\b", s, re.I)]
    often = np.array([bool(am(a) and am(b) and am(a) == am(b)) for a, b in zip(M.low, M.top)])
    o = [
        (n, *share_kept.share(d))
        for n, d in (
            ("Dose exactly that of the label", B[np.abs(q) < 0.02]),
            ("No titration in the description of the trial", B[~has(B, ti)]),
            ("No loading or induction dose in the description", B[~has(B, lo)]),
            ("Highest dose tested, rescue treatment or imputation mentioned", M[has(M, rs, 1)]),
            ("Highest dose tested, neither mentioned", M[~has(M, rs, 1)]),
            ("Highest dose tested, same amount given half as often", M[often]),
        )
    ]
    r = sorted((share_kept.share(B[m != k], n=20)[0], k) for k in m.unique())
    o += [
        (f"Without {r[0][1]} (lowest of all medicines left out)", r[0][0], np.nan, np.nan, B.nct.nunique() - (m == r[0][1]).sum()),
        (f"Without {r[-1][1]} (highest)", r[-1][0], np.nan, np.nan, B.nct.nunique() - (m == r[-1][1]).sum()),
    ]
    return pd.DataFrame(o, columns="check share lo hi trials".split())


def standard():
    """the main number by a conventional meta-analysis: ratio of the two effects of each trial, variance by the delta method with the placebo group they share; then one estimate for each medicine"""
    B = pd.read_pickle(DERIVED / "approved_dose.pkl")
    B = B[(B.zt.abs() > 3.3) & (B.x >= 0.42) & (B.x < 0.6)].drop_duplicates("nct")
    r = (B.e / B.et).values
    c = (B.s0**2).where(B.s0.notna(), 0.5 * np.minimum(B.se, B.st) ** 2).values
    v = np.maximum((B.se.values**2 + r**2 * B.st.values**2 - 2 * r * c) / B.et.values**2, 1e-6)
    d = B.nct.map(pd.read_pickle(DERIVED / "medicines.pkl").set_index("nct").drug).values
    o = [("random effects, trials", *pooled(r, v))]
    k = []
    for g in pd.unique(d):
        i = d == g
        k.append((pooled(r[i], v[i])[0] if i.sum() > 1 else r[i][0], 1 / (1 / v[i]).sum()))
    k = np.array(k)
    o.append(("random effects, one estimate for each medicine", *pooled(k[:, 0], k[:, 1])))
    return pd.DataFrame(o, columns="method share lo hi spread n".split())


if __name__ == "__main__":
    M = pd.read_pickle(DERIVED / "highest_dose.pkl")
    H = M[(M.x >= 0.42) & (M.x < 0.58)].copy()
    E = pd.read_pickle(DERIVED / "effects.pkl")
    e = E[(E.route == "groups") & (E.scale == "risk difference")]
    hi = e.groupby("nct").agg(top=("v1", "max"), low=("v1", "min"), pl=("v0", "first"))
    print("share kept at a half, main set", share_kept.line(H))
    s = H[H.scale == "risk difference"]
    q = s.nct.map(hi.top)
    w = s.nct.map(hi.pl)
    print(
        "  outcomes that are a share of people:",
        share_kept.line(s),
        "; best group under 60 %:",
        share_kept.line(s[(q < 0.6) & (w > 0.0)]),
        "; over 60 %:",
        share_kept.line(s[q >= 0.6]),
    )
    print(
        "  company tested a wide range (lowest dose an eighth or less):",
        share_kept.line(H[H.nct.isin(M[M.x <= 0.13].nct)]),
        "; only half and full:",
        share_kept.line(H[H.ndose == 2]),
    )
    with Pool(8) as p:
        A = dict(q for L in p.imap(arms, sorted(REGISTER.glob("p*.json.gz"))) for q in L)
    n1 = M.groupby("nct").ndose.first()
    reg = {n: len(set(A[n])) for n in n1.index if A.get(n)}
    lost = set(n for n in reg if reg[n] > n1[n])
    full = set(reg) - lost
    print(
        "  dose groups registered and all in the result:",
        len(full),
        "trials",
        share_kept.line(H[H.nct.isin(full)]),
        "; some missing:",
        len(lost),
        "trials",
        share_kept.line(H[H.nct.isin(lost)]),
    )
    pd.DataFrame(
        [
            (n, len(k), *share_kept.share(H[H.nct.isin(k)]))
            for n, k in (("every registered dose group reported", full), ("some missing", lost))
        ],
        columns="trials registered share lo hi with_half".split(),
    ).to_csv(RESULTS / "unreported_dose_groups.csv", index=False, float_format="%.4f")
    z = standard()
    z.to_csv(RESULTS / "conventional_meta_analysis.csv", index=False, float_format="%.4f")
    print("conventional meta-analysis of the ratios, approved dose:")
    print(z.round(3).to_string(index=False))
    z = matching()
    z.to_csv(RESULTS / "checks.csv", index=False, float_format="%.4f")
    print("match with the label, titration, rescue, rhythm:")
    print(z.round(3).to_string(index=False))
    # simulated trials: the doses and errors of the real ones, known curves; does the sum rule return the truth?
    P = pd.read_pickle(DERIVED / "comparisons.pkl")
    T0 = dose_curves.steps(P[P.x >= 0.01])
    r2 = np.random.default_rng(1)
    SIM = []
    for med, fac in ((0.18, 5.0), (0.5, 2.0), (1.0, 1.2)):
        A1 = []
        for _, x, y, V in T0:
            k = np.exp(np.log(med) + np.log(fac) * r2.normal())
            z = abs(y[-1]) / np.sqrt(V[-1, -1])
            b = abs(y[-1]) * (0.95 if z >= 2 else r2.choice([0, 0.9]))
            q = r2.multivariate_normal(b * dose_curves.saturation(x, k), V)
            q = q * np.sign(q[-1])
            if q[-1] / np.sqrt(V[-1, -1]) > 3.3:
                A1 += [(q[i], q[-1]) for i in range(len(x) - 1) if 0.42 <= x[i] < 0.58]
        A1 = np.array(A1)
        A1 = np.c_[share_kept.terms(A1[:, 0], A1[:, 1])]
        true = dose_curves.curve((np.log(med), np.log(np.log(fac))), [0.5])[0]
        SIM.append((med, fac, true, A1[:, 0].sum() / A1[:, 1].sum(), len(A1)))
        print(
            f"  simulated trials, half effect at {med} of the highest dose, spread {fac}: true share at half {true:.3f}, returned {SIM[-1][3]:.3f} ({len(A1)} comparisons)"
        )
    pd.DataFrame(SIM, columns="half_effect_at spread true returned comparisons".split()).to_csv(
        RESULTS / "simulated_trials.csv", index=False, float_format="%.4f"
    )
    with Pool(3) as p:
        Z = p.map(steep, [0.5, 0.75, 1.0, 1.25, 1.5, 2.0], chunksize=1)
    pd.DataFrame(Z, columns=["steepness", "loglik", "half"]).to_csv(RESULTS / "steepness_of_curves.csv", index=False, float_format="%.4f")
    print("steepness of the curves, log likelihood, share kept at half:", [(h, round(l, 1), round(s, 3)) for h, l, s in Z])
    # benefit and side effects of the same trials, difference of the two shares
    X = pd.read_pickle(DERIVED / "side_effects.pkl")
    B = pd.read_pickle(DERIVED / "approved_dose.pkl")
    B = B[B.zt.abs() > 3.3]
    Y = pd.read_pickle(DERIVED / "approved_dose_side_effects.pkl")

    def diff(P, Q, lo, hi):
        a = P[(P.x >= lo) & (P.x < hi)].groupby("nct")[["a", "b"]].sum()
        c = Q[(Q.x >= lo) & (Q.x < hi)].groupby("nct")[["a", "b"]].sum()
        k = a.index.intersection(c.index)
        a, c = a.loc[k].values, c.loc[k].values
        f = lambda i: a[i, 0].sum() / a[i, 1].sum() - c[i, 0].sum() / c[i, 1].sum()
        r = [f(rng.integers(0, len(k), len(k))) for _ in range(3000)]
        I = np.arange(len(k))
        return f"benefit {a[:, 0].sum() / a[:, 1].sum():.2f}, side effects {c[:, 0].sum() / c[:, 1].sum():.2f}, difference {f(I):.2f} [{np.percentile(r, 2.5):.2f}, {np.percentile(r, 97.5):.2f}] ({len(k)} trials)"

    print("same trials, half of the top dose:", diff(M, X, 0.42, 0.58))
    print("same trials, a tenth to a third of the top dose:", diff(M, X, 0.075, 0.42))
    print("same trials, half of the approved dose:", diff(B, Y, 0.42, 0.6))
    print("same trials, a tenth to a third of the approved dose:", diff(B, Y, 0.075, 0.42))
    # hard events with the approved dose as the full dose
    L = approved.approved_doses()
    ev = serious_events.events(E)
    ev = ev[[n not in serious_events.LEFT_OUT.get(k, "") for n, k in zip(ev.nct, ev.kind)]]
    ev = ev[ev.nct.isin(L.index)]
    o = []
    for (n, k, kk), D in ev.sort_values(["type", "k"]).groupby(["nct", "kind", "k"], sort=False):
        for ro in ("reported", "groups"):
            d = D[D.route == ro].groupby("dose", as_index=False).first()
            if len(d) < 2:
                continue
            top = approved.on_scale_of_trial(L, n, D.freq.iloc[0], D.unit.iloc[0])
            z = np.abs(np.log(d.dose / top)) if top == top else d.dose * 0 + 9
            i = z.idxmin()
            if z[i] > np.log(1.26):
                break
            t = d.loc[i]
            m = d.se.mean()
            [o.append((n, r.dose / t.dose, -r.eff / m, -t.eff / m, t.type)) for r in d.drop(i).itertuples()]
            break
    K = pd.DataFrame(o, columns="nct x a b type".split()).sort_values("type").drop_duplicates(["nct", "x"])
    print(
        "hard events, approved dose; half:",
        share_kept.line(K[(K.x >= 0.42) & (K.x < 0.6)]),
        "; quarter to third:",
        share_kept.line(K[(K.x >= 0.2) & (K.x < 0.42)]),
        "; double:",
        share_kept.line(K[(K.x >= 1.75) & (K.x < 2.5)]),
    )
