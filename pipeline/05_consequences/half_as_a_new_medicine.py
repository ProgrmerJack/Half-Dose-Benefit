"""Would half of the approved dose pass as a new medicine, and can single trials tell the two doses apart?

A new medicine is commonly asked to keep more than half of the effect of the old one. All trials of a medicine with both doses are taken
together, none chosen by its result; effects are positive if the dose did good.

Reads   data/derived/approved_dose.pkl, medicines.pkl and trials.pkl
Writes  data/derived/tests_passed.pkl; results/half_as_a_new_medicine.csv (one line per medicine), half_as_a_new_medicine_standards.csv
        and tests_passed.csv
Paper   Abstract; Main text, Half the dose as a new medicine; Fig. 2; Supplementary Note 5; Supplementary Tables 2, 18 and 31
"""

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, RESULTS
import share_kept

rng = np.random.default_rng(6)


def table():
    B = pd.read_pickle(DERIVED / "approved_dose.pkl")
    D = B[(B.x >= 0.42) & (B.x < 0.6)].drop_duplicates("nct").copy()
    D["drug"] = D.nct.map(pd.read_pickle(DERIVED / "medicines.pkl").set_index("nct").drug)
    D["phase"] = D.nct.map(pd.read_pickle(DERIVED / "trials.pkl").set_index("nct").phase)
    g = D.good
    cov = (D.s0**2).where(D.s0.notna(), 0.5 * np.minimum(D.se, D.st) ** 2)  # both differences share the placebo group
    D["zf"] = g * D.et / D.st
    D["zh"] = g * D.e / D.se
    D["dif"] = g * (D.et - D.e)
    D["sd"] = np.sqrt((D.se**2 + D.st**2 - 2 * cov).clip(lower=1e-12))
    D["zd"] = D.dif / D.sd
    return D


def fieller(h, f, vh, vf, c, z=1.96):
    """95 % range of the ratio h / f of two effects that share noise; none if f could be zero"""
    a, b, k = f * f - z * z * vf, h * f - z * z * c, h * h - z * z * vh
    if a <= 0:
        return np.nan, np.nan
    d = np.sqrt(max(b * b - a * k, 0.0))
    return (b - d) / a, (b + d) / a


def medicines(D):
    """all trials of a medicine taken together, each effect in units of the mean standard error of its trial: h half the dose, f the approved dose"""
    cov = (D.s0**2).where(D.s0.notna(), 0.5 * np.minimum(D.se, D.st) ** 2)
    G = (
        pd.DataFrame(
            dict(
                drug=D.drug,
                trials=1,
                h=D.good * D.e / D.m,
                f=D.good * D.et / D.m,
                vh=(D.se / D.m) ** 2,
                vf=(D.st / D.m) ** 2,
                c=cov / D.m**2,
            )
        )
        .groupby("drug")
        .sum()
    )
    G["zf"] = G.f / G.vf**0.5
    G["zh"] = G.h / G.vh**0.5
    G["share"] = G.h / G.f
    G[["lo", "hi"]] = [fieller(*r) for r in G[["h", "f", "vh", "vf", "c"]].values]
    return G


keeps = lambda G, t: (
    (G.h - t * G.f) / np.sqrt(G.vh + t * t * G.vf - 2 * t * G.c)
)  # z of the test that half the dose keeps more than the part t of the effect


def standard(G, D):
    """how many medicines pass, how many would if every half dose kept the same share, and how many if the trials are added up in other ways"""
    from scipy.stats import norm

    W = G[G.zf > 1.96]
    o = [("medicines with both doses", len(G)), ("approved dose beats placebo", len(W)), ("half beats placebo", (W.zh > 1.96).sum())]
    for t in (0.5, 2 / 3, 0.8):
        o += [
            (f"keeps more than {100 * t:.0f} %", (keeps(W, t) > 1.96).sum()),
            (f"keeps less than {100 * t:.0f} %", (keeps(W, t) < -1.96).sum()),
        ]
    o += [("approved dose better than half", (keeps(W, 1.0) < -1.96).sum())] + [
        (
            f"expected to pass if every half dose kept {100 * s:.0f} %",
            norm.cdf((s - 0.5) * W.f / np.sqrt(W.vh + 0.25 * W.vf - W.c) - 1.96).sum(),
        )
        for s in (0.5, 0.7, 0.82, 0.9, 1.0)
    ]
    M1 = W.f - 1.96 * W.vf**0.5
    o += [
        (
            "fixed margin: upper limit of the loss below half of the lower limit of the effect",
            ((W.f - W.h) + 1.96 * np.sqrt(W.vf + W.vh - 2 * W.c) < 0.5 * M1).sum(),
        )
    ]
    c = (D.s0**2).where(D.s0.notna(), 0.5 * np.minimum(D.se, D.st) ** 2)
    z = pd.DataFrame(dict(m=D.drug, f=D.good * D.et / D.st, k=D.good * (D.e - 0.5 * D.et) / np.sqrt(D.se**2 + 0.25 * D.st**2 - c)))
    s = z.groupby("m")[["f", "k"]].agg(lambda v: v.sum() / len(v) ** 0.5)
    b = z.loc[z.f.abs().groupby(z.m).idxmax()]
    for n, q in (("z values of the trials added up", s), ("clearest trial of each medicine only", b)):
        q = q[q.f > 1.96]
        o += [
            (n + ": approved dose beats placebo", len(q)),
            (n + ": passes", (q.k > 1.96).sum()),
            (n + ": keeps less", (q.k < -1.96).sum()),
        ]
    return pd.DataFrame(o, columns=["what", "medicines"])


def rate(num, den, by, n=5000):
    """share with its range, medicines drawn again"""
    G = pd.DataFrame(dict(a=np.asarray(num & den, float), b=np.asarray(den, float), m=np.asarray(by))).groupby("m")[["a", "b"]].sum().values
    b = G[rng.integers(0, len(G), (n, len(G)))].sum(1)
    q = np.percentile(b[:, 0] / b[:, 1], [2.5, 97.5])
    return int(G[:, 0].sum()), int(G[:, 1].sum()), G[:, 0].sum() / G[:, 1].sum(), *q


if __name__ == "__main__":
    D = table()
    D.to_pickle(DERIVED / "tests_passed.pkl")
    f, h, b, p3 = D.zf > 1.96, D.zh > 1.96, D.zd > 1.96, D.phase.str.contains("PHASE3")
    o = []
    for n, a, c in (
        ("half passes where the approved dose passes", h, f),
        ("the same in phase 3", h, f & p3),
        ("the same in phase 2", h, f & ~p3),
        ("approved dose passes", f, f | True),
        ("half passes", h, h | True),
        ("approved dose better than half of it", b, b | True),
        ("the same in phase 3", b, p3),
        ("half better than the approved dose", D.zd < -1.96, b | True),
    ):
        r = rate(a, c, D.drug)
        o.append((n, *r))
        print(f"{n:46s}{r[0]:4d} of {r[1]:4d} = {r[2]:.3f} [{r[3]:.3f}, {r[4]:.3f}]")
    pd.DataFrame(o, columns="what n of share lo hi".split()).to_csv(RESULTS / "tests_passed.csv", index=False, float_format="%.4f")
    m = D.groupby("drug").agg(trials=("nct", "size"), shown=("zd", lambda v: (v > 1.96).any()))
    w = D.assign(u=D.dif / D.sd**2, v=1 / D.sd**2, k=D.st)
    print(
        "trials",
        len(D),
        "; medicines",
        len(m),
        "; with at least one trial showing the approved dose better than half of it:",
        int(m.shown.sum()),
        f"= {m.shown.mean():.3f}",
    )
    q = D.assign(s=D.zd).groupby("drug").s.agg(lambda v: v.sum() / len(v) ** 0.5)
    print(
        "all trials of a medicine taken together (sum of z over root of their number):", int((q > 1.96).sum()), f"= {(q > 1.96).mean():.3f}"
    )
    G = medicines(D)
    G["passes"] = (G.zf > 1.96) & (keeps(G, 0.5) > 1.96)
    G.to_csv(RESULTS / "half_as_a_new_medicine.csv", float_format="%.5f")
    N = standard(G, D)
    N.to_csv(RESULTS / "half_as_a_new_medicine_standards.csv", index=False, float_format="%.4f")
    print("\nHALF THE DOSE AS IF IT WERE A NEW MEDICINE\n" + N.round(1).to_string(index=False))
    s = share_kept.share(pd.read_pickle(DERIVED / "approved_dose.pkl").query("(zt>3.3 or zt<-3.3) and x>=.42 and x<.6"))
    print(
        "share kept at half %.3f [%.3f, %.3f]: a trial needs %.0f times the people to tell the full dose from half of it as from placebo [%.0f, %.0f]"
        % (*s[:3], 1 / (1 - s[0]) ** 2, 1 / (1 - s[1]) ** 2, 1 / (1 - s[2]) ** 2)
    )
    print("median z of the approved dose against placebo %.1f, against half of it %.2f" % (D.zf.median(), D.zd.median()))
