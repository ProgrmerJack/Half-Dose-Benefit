"""Was the approved dose chosen from these very trials? Trials that began after the first US approval of a medicine cannot have shaped that choice.

Reads   data/derived/approved_dose.pkl and trials.pkl; data/raw/fda/drugsatfda.zip
Writes  nothing; prints the shares before and after approval
Paper   Main text, Half the dose, most of the benefit; Extended Data Table 1; Supplementary Table 27
"""

import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED
import approved
import share_kept
from medicine_names import first_approval

if __name__ == "__main__":
    F = first_approval()
    A = approved.approved_doses()
    T = pd.read_pickle(DERIVED / "trials.pkl").set_index("nct")
    B = pd.read_pickle(DERIVED / "approved_dose.pkl")
    U = B
    d = B.nct.map(A.drug).map(F)
    st = B.nct.map(T.start)
    late = (st > d) & d.notna()
    early = (st <= d) & d.notna()
    print(
        "medicines with a date:",
        B.nct.map(A.drug)[d.notna()].nunique(),
        "; trials begun after approval",
        B.nct[late].nunique(),
        "before",
        B.nct[early].nunique(),
    )
    S = B.zt.abs() > 3.3
    print(f"{'':20s}{'begun before approval':30s}{'begun after approval':30s}{'after, none chosen by result'}")
    for lo, hi, n in (
        (0.075, 0.29, "tenth to quarter"),
        (0.29, 0.42, "a third"),
        (0.42, 0.6, "a half"),
        (0.6, 0.8, "two thirds"),
        (1.25, 1.75, "one and a half"),
        (1.75, 2.5, "double"),
        (1.75, 6, "double and more"),
    ):
        q = (B.x >= lo) & (B.x < hi)
        print(f"{n:20s}{share_kept.line(B[q & early & S]):30s}{share_kept.line(B[q & late & S]):30s}{share_kept.line(U[q & late])}")
