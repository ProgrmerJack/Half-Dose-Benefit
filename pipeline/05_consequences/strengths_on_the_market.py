"""Can half or a quarter of the highest approved dose be given with the tablets and capsules on the US market, and how much waste would cancel
the gain?

One or two whole units at a time, or no more than the full dose needs.

Reads   data/raw/fda/drugsatfda.zip; data/derived/approved_dose.pkl; lib/label_doses.py
Writes  results/strengths_on_the_market.csv and strengths_summary.csv
Paper   Main text, Doses in use and limited supplies; Supplementary Note 11; Supplementary Table 4
"""

import pathlib
import re
import sys
import zipfile

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, FDA_PRODUCTS, RESULTS
import approved
import share_kept

OTHER = (
    "loxapine risperidone roflumilast estradiol methylnaltrexone".split()
)  # sold as tablets or capsules too, but tested here as an inhalation, an injection or a cream


def shelf():
    z = zipfile.ZipFile(FDA_PRODUCTS)
    rd = lambda n, k, c: pd.DataFrame([l.split("\t")[:k] for l in z.read(n).decode("latin1").splitlines()[1:]], columns=c.split())
    P = rd("Products.txt", 7, "appl prod form strength ref name ai").merge(
        rd("MarketingStatus.txt", 3, "st appl prod"), on=["appl", "prod"]
    )
    return P[P.st.isin(["1", "2"]) & ~P.ai.str.contains(";", regex=False)]


def mg(s):
    m = re.match(r"\s*(?:EQ\s*)?(\d*\.?\d+)\s*(MG|MCG|GM|G)\b(?!\s*/)", s.upper().replace(",", ""))
    return float(m[1]) * {"MG": 1, "MCG": 1e-3, "GM": 1e3, "G": 1e3}[m[2]] if m else None


if __name__ == "__main__":
    P = shelf()
    B = pd.read_pickle(DERIVED / "approved_dose.pkl")
    B = B[B.zt.abs() > 3.3]
    A = approved.approved_doses()
    A = A[A.index.isin(B.nct)]
    U = (
        A.groupby(["drug", "amount", "times"])
        .size()
        .reset_index(name="trials")
        .sort_values(["drug", "trials", "amount"])
        .drop_duplicates("drug", keep="last")
        .sort_values("drug")
    )
    o = []  # the use tested most often
    for r in U.itertuples():
        k = r.drug.lower().split()[0]
        q = P[P.ai.str.lower().str.contains(r"\b" + re.escape(k))]
        t = q[
            q.form.str.contains("TABLET|CAPSULE") & q.form.str.contains("ORAL") & ~q.form.str.contains("SUSPENSION|CHEWABLE|EFFERVESCENT")
        ]
        if r.drug in OTHER or not len(t) or len(t) < 0.3 * len(q):
            continue
        s = sorted({round(v, 5) for v in map(mg, t.strength) if v})
        full = [n for n in (1, 2, 3, 4) if any(abs(n * x / r.amount - 1) < 0.02 for x in s)]
        if not full:
            continue
        m = max(2, min(full))
        best = lambda lo, hi: next((f"{n} x {x:g} mg" for n in range(1, m + 1) for x in reversed(s) if lo <= n * x / r.amount <= hi), "")
        o.append(
            (
                r.drug,
                r.amount,
                {0: "once"}.get(r.times, round(r.times, 3)),
                r.trials,
                ", ".join(f"{x:g}" for x in s),
                best(0.42, 0.6),
                best(0.2, 0.3),
                best(0.32, 0.68),
            )
        )
    T = pd.DataFrame(o, columns="medicine highest_amount times_per_day trials strengths_mg half quarter third_to_two_thirds".split())
    T.to_csv(RESULTS / "strengths_on_the_market.csv", index=False)
    f = lambda c: int((T[c] != "").sum())
    print(
        len(T),
        "medicines tested as tablets or capsules whose full dose is on the US market; half of it:",
        f("half"),
        "; a quarter:",
        f("quarter"),
        "; a third to two thirds:",
        f("third_to_two_thirds"),
    )
    print("no half:", T[T.half == ""].medicine.tolist())
    print("no third to two thirds:", T[T.third_to_two_thirds == ""].medicine.tolist())
    S = [
        ("tablets and capsules", len(T), np.nan, np.nan),
        ("half on the market", f("half"), np.nan, np.nan),
        ("a quarter on the market", f("quarter"), np.nan, np.nan),
        ("a third to two thirds on the market", f("third_to_two_thirds"), np.nan, np.nan),
    ]
    for n, lo, hi, k in (
        ("waste that cancels the gain at half the dose", 0.42, 0.6, 2),
        ("waste that cancels the gain at a quarter", 0.22, 0.29, 4),
    ):
        v = share_kept.share(B[(B.x >= lo) & (B.x < hi)])
        S.append((n, *(1 - 1 / (k * x) for x in v[:3])))
        print(n, "%.2f [%.2f, %.2f]" % S[-1][1:])
    pd.DataFrame(S, columns="what value lo hi".split()).to_csv(RESULTS / "strengths_summary.csv", index=False, float_format="%.4f")
