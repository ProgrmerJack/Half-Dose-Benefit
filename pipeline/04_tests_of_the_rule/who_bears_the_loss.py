"""Who loses at a lower dose: everyone a little, or a few patients everything?

If a few lost everything, the results on the lower dose would be a mixture of the results on the full dose and on placebo, and would
spread more widely, by an amount that can be calculated. Simulated patients in the same trials show what the measure returns when the
truth is known. A second test compares the easiest with the hardest goal of the same scale.

Reads   data/raw/register/; data/derived/highest_dose.pkl
Writes  data/derived/spread.pkl and easy_and_hard_goals.pkl; results/extra_spread.csv, spread_between_patients.csv,
        patients_who_lose_everything.csv and easy_and_hard_goals.csv
Paper   Main text, The loss is largely shared; Fig. 5; Extended Data Table 6; Supplementary Methods 7; Supplementary Tables 16, 17 and 24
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
import group_doses
import outcome_records
from outcome_records import weeks
from patient_spread import first_outcome, usable

num = outcome_records.num

# ---------- reading: raw means with standard deviations; shares of patients who reach a goal
GOAL = {
    "PASI": (r"PASI|Psoriasis Area", {50, 75, 90, 100}, 0),
    "EASI": (r"EASI|Eczema Area", {50, 75, 90, 100}, 0),
    "ACR": (r"\bACR|American College of Rheum", {20, 50, 70}, 0),
    "weight": (r"weight", {5, 10, 15, 20, 25}, 1),
    "HbA1c": (r"HbA1c|A1C|gly\w*ed h(?:a)?emoglobin", {7.0, 6.5, 5.7}, 0),
    "migraine": (r"migraine|headache", {50, 75, 100}, 1),
    "pain": (r"\bpain", {30, 50, 70}, 1),
}

TIME = re.compile(
    r"(?:week|day|month|year|visit|period|hour|cycle|part)s?\s*\d+(?:\.\d+)?(?:\s*(?:,|and|to|-|–)\s*\d+(?:\.\d+)?)*|\d+(?:\.\d+)?\s*-?\s*(?:week|day|month|year|hour)s?|\(?\bn\s*=[^)]*\)?",
    re.I,
)


def cuts(t, valid, percent):
    t = TIME.sub(" ", t)
    return {
        float(v)
        for v in re.findall(r"(?<![\d.])(\d+(?:\.\d+)?)" + (r"\s*(?:%|percent)" if percent else r"(?![\d.]*\d)"), t, re.I)
        if float(v) in valid
    }


def people(o):
    """every class of an outcome counted in people: label, {group: (share, n)}"""
    pt = (o.get("paramType") or "").upper()
    un = (o.get("unitOfMeasure") or "").lower()
    den = {c["groupId"]: num(c["value"]) for d in o.get("denoms", [])[:1] for c in d.get("counts", [])}
    if not (pt == "COUNT_OF_PARTICIPANTS" or (pt == "NUMBER" and re.search(r"participant|patient|subject|percent|%|proportion", un))):
        return
    for c in o.get("classes", []):
        dn = {q["groupId"]: num(q["value"]) for d in c.get("denoms", [])[:1] for q in d.get("counts", [])}
        for a in c.get("categories", []):
            R = {}
            for m in a.get("measurements", []):
                v = num(m.get("value"))
                n = dn.get(m["groupId"]) or den.get(m["groupId"])
                if v is None or not n or n < 10:
                    continue
                p = v / 100 if re.search(r"percent|%", un) else (v if re.search(r"proportion", un) and v <= 1 else v / n)
                if 0 <= p <= 1:
                    R[m["groupId"]] = (p, n)
            if len(R) >= 3:
                yield " ".join(((c.get("title") or "") + " " + (a.get("title") or "")).split()), R


def one(x):
    n = x["protocolSection"]["identificationModule"]["nctId"]
    S, G = [], []
    for k, o in enumerate(x.get("resultsSection", {}).get("outcomeMeasuresModule", {}).get("outcomeMeasures", [])):
        t = o.get("title", "")
        pt = (o.get("paramType") or "").upper()
        dt = (o.get("dispersionType") or "").lower().replace("_", " ")
        if o.get("reportingStatus") not in (None, "POSTED") or outcome_records.SAFE.search(t):
            continue
        raw = pt == "MEAN" and "standard deviation" in dt
        fam = [] if raw else [f for f, (rx, _, _) in GOAL.items() if re.search(rx, t, re.I)]
        if not raw and not fam:
            continue
        r, _ = group_doses.read_doses([(g["id"], g.get("title", ""), g.get("description", "")) for g in o.get("groups", [])])
        if r is None or r["back"] == "unmatched":
            continue
        P, D = r["P"], r["D"]
        fr = (o.get("timeFrame") or "")[:120]
        if raw:
            den = {c["groupId"]: num(c["value"]) for d in o.get("denoms", [])[:1] for c in d.get("counts", [])}
            cl = [c for c in o.get("classes", []) if len(c.get("categories", [])) == 1]
            if len(cl) > 1:
                cl = [
                    c
                    for c in cl
                    if not re.search(r"baseline|day 0|week 0|screening", c.get("title") or "", re.I)
                    or re.search(r"change|cfb", c.get("title") or "", re.I)
                ] or cl
            for c in reversed(cl):  # the last usable time, as in the main analysis
                dn = {q["groupId"]: num(q["value"]) for d in c.get("denoms", [])[:1] for q in d.get("counts", [])}
                V = {}
                for m in c["categories"][0].get("measurements", []):
                    v, s = num(m.get("value")), num(m.get("spread"))
                    q = dn.get(m["groupId"]) or den.get(m["groupId"])
                    if v is not None and s and s > 0 and q and q >= 10:
                        V[m["groupId"]] = (v, s, q)
                if P in V and sum(i in V for i in D) >= 2:
                    S += [(n, k, o.get("type"), t[:160], D[i], *V[i], *V[P]) for i in D if i in V]
                    break
        for f in fam:
            rx, valid, pc = GOAL[f]
            if (
                re.search(r"extension|open[- ]label|\bOL\b|maintain|re-?treat|time to|at each|gain(?!ing control)", t, re.I)
                or (f == "weight" and not re.search(r"los[st]|losing|reduc|decreas", t, re.I))
                or (f == "pain" and re.search(r"ACR", t))
            ):
                continue
            for lab, R in people(o):
                if re.search(r"\b(?:no|not|non|without)\b|non-?respon|\bIGA|\bPGA|IGA\b|baseline", lab, re.I):
                    continue
                q = cuts(lab, valid, pc) or (cuts(t, valid, pc) if len(cuts(t, valid, pc)) == 1 else set())
                w = weeks(lab)
                w = w if w == w else weeks(fr)
                if len(q) == 1 and w == w and P in R and sum(i in R for i in D) >= 2:
                    G += [(n, k, o.get("type"), f, q.copy().pop(), round(w, 1), D[i], *R[i], *R[P], t[:110], lab[:50]) for i in D if i in R]
    return S, G


def page(p):
    o = [one(x) for x in json.load(gzip.open(p, "rt"))]
    return [r for a, _ in o for r in a], [r for _, b in o for r in b]


# ---------- (1) spread
rule = lambda x: np.clip(1 + 0.132 * np.log2(x), 0.2, 0.97)  # the usual share kept, for the weights only


def steps(S):
    L = []
    for (n, k), D in S.groupby(["nct", "k"], sort=False):
        d = D.groupby("dose", as_index=False).first()
        if len(d) >= 2:
            t = d.iloc[-1]
            L += [
                (n, k, D.type.iloc[0], D.out.iloc[0], q.dose / t.dose, q.m1, q.sd1, q.n1, t.m1, t.sd1, t.n1, t.m0, t.sd0, t.n0)
                for q in d.iloc[:-1].itertuples()
            ]
    return pd.DataFrame(L, columns="nct k type out x mh sh nh m1 s1 n1 m0 s0 n0".split())


def measure(P):
    """X: excess of the variance; E: excess if a few lose everything, both without bias; g: weight from the sizes of the groups and of the effect only"""
    D = P.m1 - P.m0
    s = (P.mh - P.m0) / D
    U = ((P.nh - 1) * P.sh**2 + (P.n1 - 1) * P.s1**2 + (P.n0 - 1) * P.s0**2) / (P.nh + P.n1 + P.n0 - 3)
    r = rule(P.x)
    X = (P.sh**2 - s * P.s1**2 - (1 - s) * P.s0**2) / U
    E = ((P.mh - P.m0) * (P.m1 - P.mh) + P.sh**2 / P.nh) / U
    return P.assign(
        z=(D / np.sqrt(P.s1**2 / P.n1 + P.s0**2 / P.n0)).abs(),
        d=(D / U**0.5).abs(),
        s=s,
        X=X,
        E=E,
        g=r * (1 - r) * np.minimum(D**2 / U, 16) / (2 / (P.nh - 1) + r**2 * 2 / (P.n1 - 1) + (1 - r) ** 2 * 2 / (P.n0 - 1)),
    )


def capped(P, c=0.05):
    """one line per trial; no trial carries more than a share c of the weight"""
    k = np.unique(P.nct.values, return_inverse=True)[1]
    a, b, w = [
        np.bincount(k, v)
        for v in ((P.g * P.X).values, (P.g * P.E).values, (P.g * rule(P.x) * (1 - rule(P.x)) * np.minimum(P.d**2, 16)).values)
    ]
    f = np.ones(len(a))
    if len(a) * c > 1.3:
        for _ in range(100):
            lim = c * (w * f).sum()
            o = w * f > lim * 1.001
            if not o.any():
                break
            f[o] = lim / w[o]
    return np.c_[a * f, b * f]


def ratio(G, n=3000, seed=1):
    r = np.random.default_rng(seed).integers(0, len(G), (n, len(G)))
    b = G[r].sum(1)
    b = b[:, 0] / b[:, 1]
    return G[:, 0].sum() / G[:, 1].sum(), np.percentile(b, 2.5), np.percentile(b, 97.5), len(G)


show = lambda v: "%5.2f [%.2f, %.2f]  %d trials" % v

WORLD = ("a few lose everything", "one in three loses half", "everyone loses a little", "everyone loses a little, scale with a floor")


def world(a):
    """simulated patients with the sizes, means and spreads of the real trials; cv: how much patients differ in their response to the full dose"""
    P, kind, seed, cv = a
    r = np.random.default_rng(seed)
    L = []
    for q in P.itertuples():
        D = q.m1 - q.m0
        s = min(max(q.s, 0.05), 0.98)
        sd = q.s0
        e = np.sign(D)
        N = [int(q.n0), int(q.nh), int(q.n1)]
        b = lambda n: D * (1 + cv * r.standard_normal(n))
        y = [q.m0 + sd * r.standard_normal(n) for n in N]
        keep = (
            (r.random(N[1]) < s) * 1.0
            if kind == WORLD[0]
            else (np.where(r.random(N[1]) < min(1, (1 - s) / 0.5), 0.5, 1.0) if kind == WORLD[1] else np.full(N[1], s))
        )
        y[1] = y[1] + b(N[1]) * keep
        y[2] = y[2] + b(N[2])
        if kind == WORLD[3]:
            y = [
                e * np.minimum(e * v, e * q.m0 + 1.5 * sd) for v in y
            ]  # nobody can improve by more than 1.5 spreads over the mean of the placebo group
        L.append(
            (
                q.nct,
                q.k,
                q.type,
                q.out,
                q.x,
                y[1].mean(),
                y[1].std(ddof=1),
                N[1],
                y[2].mean(),
                y[2].std(ddof=1),
                N[2],
                y[0].mean(),
                y[0].std(ddof=1),
                N[0],
            )
        )
    v = capped(measure(pd.DataFrame(L, columns="nct k type out x mh sh nh m1 s1 n1 m0 s0 n0".split())))
    return v[:, 0].sum() / v[:, 1].sum()


def partly(a):
    """simulated patients: a part c of the loss falls on patients who lose everything, the rest is shared by the others"""
    P, c, seed, cv = a
    r = np.random.default_rng(seed)
    L = []
    for q in P.itertuples():
        D = q.m1 - q.m0
        s = min(max(q.s, 0.05), 0.98)
        N = [int(q.n0), int(q.nh), int(q.n1)]
        b = lambda n: D * (1 + cv * r.standard_normal(n))
        y = [q.m0 + q.s0 * r.standard_normal(n) for n in N]
        f = c * (1 - s)
        y[1] = y[1] + b(N[1]) * np.where(r.random(N[1]) < f, 0.0, s / (1 - f))
        y[2] = y[2] + b(N[2])
        L.append(
            (
                q.nct,
                q.k,
                q.type,
                q.out,
                q.x,
                y[1].mean(),
                y[1].std(ddof=1),
                N[1],
                y[2].mean(),
                y[2].std(ddof=1),
                N[2],
                y[0].mean(),
                y[0].std(ddof=1),
                N[0],
            )
        )
    v = capped(measure(pd.DataFrame(L, columns="nct k type out x mh sh nh m1 s1 n1 m0 s0 n0".split())))
    return v[:, 0].sum() / v[:, 1].sum()


def losers(A, found, pool, kept=0.82):
    """largest number of 100 patients who can lose the whole benefit at half the dose, for patients who respond alike or differ by a quarter or a half in their response to the full dose; spread on the full dose over placebo"""
    G = (0, 0.15, 0.3, 0.45, 0.6)
    J = [(A, c, i, cv) for cv in (0, 0.25, 0.5) for c in G for i in range(16)]
    v = np.array(pool.map(partly, J, chunksize=4)).reshape(3, len(G), 16).mean(2)
    o = [
        (f"differ by {cv}", 100 * (1 - kept) * np.interp(found[2], v[i], G), 100 * (1 - kept) * np.interp(found[0], v[i], G), np.nan)
        for i, cv in enumerate((0, 0.25, 0.5))
    ]
    q = A.drop_duplicates("nct")
    r = np.random.default_rng(1)
    for n, d in (("spread on the full dose over placebo", q), ("the same, effect above one spread", q[q.d > 1])):
        w = (1 / (1 / d.n1 + 1 / d.n0)).values
        l = np.log(d.s1 / d.s0).values
        J = r.integers(0, len(d), (4000, len(d)))
        o.append((n, np.exp(np.average(l, weights=w)), *np.exp(np.percentile((l[J] * w[J]).sum(1) / w[J].sum(1), [2.5, 97.5]))))
    return pd.DataFrame(o, columns="what value a b".split())


def groups(P):
    """spread on the lower dose over the spread on the full dose, by the size of the effect: found, and expected in the two worlds"""
    P = P.drop_duplicates("nct")
    w = 1 / (1 / P.nh + 1 / P.n1)
    s = P.s.clip(0.02, 0.98)
    U = ((P.nh - 1) * P.sh**2 + (P.n1 - 1) * P.s1**2 + (P.n0 - 1) * P.s0**2) / (P.nh + P.n1 + P.n0 - 3)
    m = s * P.s1**2 + (1 - s) * P.s0**2
    P = P.assign(w=w, l=np.log(P.sh / P.s1), few=0.5 * np.log((m + P.E.clip(lower=0) * U) / P.s1**2), all=0.5 * np.log(m / P.s1**2))
    o = []
    for lo, hi, n in (
        (0, 0.5, "below 0.5"),
        (0.5, 1, "0.5 to 1"),
        (1, 2, "1 to 2"),
        (2, 99, "above 2"),
        (1, 99, "above 1"),
        (0, 99, "all"),
    ):
        q = P[(P.d >= lo) & (P.d < hi)]
        v = q[["l", "w"]].values
        b = v[np.random.default_rng(2).integers(0, len(v), (4000, len(v)))]
        b = np.exp((b[..., 0] * b[..., 1]).sum(1) / b[..., 1].sum(1))
        f = lambda c: np.exp(np.average(q[c], weights=q.w))
        o.append((n, len(q), f("l"), np.percentile(b, 2.5), np.percentile(b, 97.5), f("few"), f("all")))
    return pd.DataFrame(o, columns="effect trials ratio lo hi few_lose_all all_lose_little".split())


# ---------- (2) goals
def pairs(G):
    """per trial and scale the easiest and the hardest goal at one time: the last time of the first outcome, primary outcomes first"""
    L = []
    for (n, f), D in G.groupby(["nct", "fam"]):
        D = D.sort_values(["type", "k"])
        D = D.assign(first=(D.type != "PRIMARY") * 1000 + D.k)
        best = None
        for w, F in D.groupby("t"):
            F = F.drop_duplicates(["cut", "dose"])
            if F.cut.nunique() >= 2:
                best = max(best or (-1e9, 0, None), (-F["first"].min(), w, F), key=lambda v: v[:2])
        if best is None or best[2] is None:
            continue
        F = best[2]
        e, h = (F.cut.max(), F.cut.min()) if f == "HbA1c" else (F.cut.min(), F.cut.max())
        a, b = [F[F.cut == c].set_index("dose") for c in (e, h)]
        k = sorted(set(a.index) & set(b.index))
        if len(k) < 2:
            continue
        a, b = a.loc[k], b.loc[k]
        if (
            (a.p1.values + 1e-9 < b.p1.values).any()
            or a.p0.iloc[0] + 1e-9 < b.p0.iloc[0]
            or (abs(a.n1.values / b.n1.values - 1) > 0.1).any()
        ):
            continue
        t = a.iloc[-1]
        z = (t.p1 - t.p0) / np.sqrt(t.p1 * (1 - t.p1) / t.n1 + t.p0 * (1 - t.p0) / t.n0 + 1e-9)
        for i, d in enumerate(k[:-1]):
            L.append(
                (
                    n,
                    f,
                    best[1],
                    e,
                    h,
                    d / k[-1],
                    z,
                    a.p0.iloc[0],
                    a.p1.iloc[i],
                    t.p1,
                    b.p0.iloc[0],
                    b.p1.iloc[i],
                    b.p1.iloc[-1],
                    a.n1.iloc[i],
                    a.title.iloc[0],
                    b.title.iloc[0],
                    a.lab.iloc[0],
                    b.lab.iloc[0],
                )
            )
    return pd.DataFrame(L, columns="nct fam weeks easy hard x z e0 eh e1 h0 hh h1 n t_easy t_hard l_easy l_hard".split())


def kept(Q, n=4000, seed=3):
    """share of the extra patients kept at the easiest goal, at the hardest goal, and their difference"""
    G = pd.DataFrame(dict(n=Q.nct, a=Q.eh - Q.e0, b=Q.e1 - Q.e0, c=Q.hh - Q.h0, d=Q.h1 - Q.h0)).groupby("n").sum().values
    f = lambda S: (S[..., 0] / S[..., 1], S[..., 2] / S[..., 3])
    u, v = f(G.sum(0))
    p, q = f(G[np.random.default_rng(seed).integers(0, len(G), (n, len(G)))].sum(1))
    c = lambda w: tuple(np.percentile(w, [2.5, 97.5]))
    return (u, *c(p)), (v, *c(q)), (u - v, *c(p - q)), len(G)


def shifted(Q):
    """share kept at the hardest goal if everybody loses the same small part: the whole bell-shaped distribution moves, by the part seen at the easiest goal"""
    from scipy.stats import norm

    z = lambda p: norm.ppf(np.clip(p, 0.003, 0.997))
    q = Q[(Q.e1 - Q.e0 > 0.02)]
    s = ((z(q.eh) - z(q.e0)) / (z(q.e1) - z(q.e0))).clip(-0.5, 1.5)
    h = norm.cdf(z(q.h0) + s * (z(q.h1) - z(q.h0))) - norm.cdf(z(q.h0))
    return h.sum() / (norm.cdf(z(q.h1)) - norm.cdf(z(q.h0))).sum(), (q.hh - q.h0).sum() / (q.h1 - q.h0).sum()


if __name__ == "__main__":
    F = sorted(REGISTER.glob("p*.json.gz"))
    with Pool(6) as p:
        O = list(p.imap_unordered(page, F))
    S = pd.DataFrame([r for a, _ in O for r in a], columns="nct k type out dose m1 sd1 n1 m0 sd0 n0".split()).sort_values(
        ["nct", "k", "dose"]
    )
    G = pd.DataFrame([r for _, b in O for r in b], columns="nct k type fam cut t dose p1 n1 p0 n0 title lab".split()).sort_values(
        ["nct", "k", "dose"]
    )
    M = pd.read_pickle(DERIVED / "highest_dose.pkl")
    main = set(M.nct)
    kind = M.drop_duplicates("nct").set_index("nct").kind
    P = measure(steps(S))
    P["kind"] = P.nct.map(kind)
    P.to_pickle(DERIVED / "spread.pkl")
    A = usable(P[P.nct.isin(main)])
    half = A[(A.x >= 0.42) & (A.x < 0.58)]
    felt = A.kind.isin(["felt", "event"])
    print(
        "outcomes given as raw means with standard deviations by dose:",
        P.nct.nunique(),
        "trials; read trials in which the full dose clearly worked on such an outcome:",
        A.nct.nunique(),
    )
    print("measure: 1 = a few lose everything, 0 = shared by all")
    SETS = (
        ("all lower doses", first_outcome(A)),
        ("half the dose", first_outcome(half)),
        ("primary outcomes only", first_outcome(A[A.type == "PRIMARY"])),
        ("main outcome felt", first_outcome(A[felt])),
        ("main outcome measured", first_outcome(A[~felt])),
        ("groups of 50 or more", first_outcome(A[A[["nh", "n1", "n0"]].min(axis=1) >= 50])),
        ("all trials, read or not", first_outcome(usable(P))),
        ("spreads within a factor of two", first_outcome(usable(P[P.nct.isin(main)], 2))),
    )
    V = [(n, *ratio(capped(D))) for n, D in SETS]
    [print(f"   {v[0]:32s}{show(v[1:])}") for v in V]
    W = []
    with Pool(6) as p:
        for name, D in (("all lower doses", first_outcome(A)), ("main outcome felt", first_outcome(A[felt]))):
            print("simulated patients in the trials of:", name)
            for w in WORLD:
                for cv in (0, 0.5) if w in WORLD[:3:2] else (0,):
                    v = np.array(p.map(world, [(D, w, i, cv) for i in range(40)]))
                    W.append((name + ": " + w, cv, v.mean()))
                    print(
                        f"   {w:46s}{'patients alike' if cv == 0 else 'patients differ by half':26s}{v.mean():5.2f} (single runs {v.min():.2f} to {v.max():.2f})"
                    )
    with Pool(12) as p:
        K = losers(first_outcome(A), V[0][1:], p)
        K.to_csv(RESULTS / "patients_who_lose_everything.csv", index=False, float_format="%.4f")
        print("of 100 patients at half the dose, at most (and best guess) so many lose everything:")
        print(K.round(3).to_string(index=False))
    pd.concat(
        [pd.DataFrame(V, columns="group measure lo hi trials".split()), pd.DataFrame(W, columns="group differ measure".split())]
    ).to_csv(RESULTS / "extra_spread.csv", index=False, float_format="%.4f")
    q = first_outcome(A).drop_duplicates("nct")
    print(
        "spread on the full dose over spread on placebo: %.3f" % np.exp(np.average(np.log(q.s1 / q.s0), weights=1 / (1 / q.n1 + 1 / q.n0)))
    )
    T = groups(first_outcome(half))
    T.to_csv(RESULTS / "spread_between_patients.csv", index=False, float_format="%.4f")
    print("\nspread on half the dose over spread on the full dose, by the size of the effect (in spreads)")
    print(T.round(3).to_string(index=False))
    Q = pairs(G)
    Q.to_pickle(DERIVED / "easy_and_hard_goals.pkl")
    Q = Q[(Q.z > 3.3) & (Q.x >= 0.02) & (Q.x < 0.9)]
    q = Q[Q.nct.isin(main)]
    print("\neasiest and hardest goal of one scale at one time:", Q.nct.nunique(), "trials, read", q.nct.nunique())
    R = []
    for n, D in (
        ("half the dose", q[(q.x >= 0.42) & (q.x < 0.58)]),
        ("a third or less", q[q.x < 0.42]),
        ("all lower doses", q),
        ("half the dose, all trials", Q[(Q.x >= 0.42) & (Q.x < 0.58)]),
    ) + tuple((f, q[q.fam == f]) for f in ("PASI", "EASI", "ACR", "weight", "HbA1c")):
        e, h, d, k = kept(D)
        R.append((n, *e, *h, *d, k, *shifted(D)))
        print(
            f"   {n:26s}easiest %.2f [%.2f, %.2f]  hardest %.2f [%.2f, %.2f]  difference %.2f [%.2f, %.2f]  {k} trials; hardest, if everyone loses the same part %.2f"
            % (*e, *h, *d, R[-1][-2])
        )
    pd.DataFrame(R, columns="group easy easy_lo easy_hi hard hard_lo hard_hi diff diff_lo diff_hi trials shifted found".split()).to_csv(
        RESULTS / "easy_and_hard_goals.csv", index=False, float_format="%.4f"
    )
