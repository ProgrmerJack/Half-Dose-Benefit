"""One line for each trial and lower dose: its effect over placebo beside that of the highest dose tested, from the first usable main outcome.

Reads   data/derived/effects.pkl
Writes  data/derived/comparisons.pkl
Paper   Methods, Share of the effect
"""

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED
from share_kept import BINS, comparisons, first_outcome, line, terms

if __name__ == "__main__":
    R = pd.read_pickle(DERIVED / "effects.pkl")
    P = first_outcome(comparisons(R))
    P.to_pickle(DERIVED / "comparisons.pkl")
    S = P[P.zt.abs() > 3.3]
    print(
        "trials",
        P.nct.nunique(),
        "; top dose clearly works in",
        S.nct.nunique(),
        "; reported / groups",
        S.drop_duplicates("nct").route.value_counts().to_dict(),
    )
    print(f"{'':16s}{'top z > 3.3':28s}{'top z > 5':28s}{'low z > 3.3':28s}{'by either (a+b)':28s}median")
    for lo, hi, n in BINS:
        D = P[(P.x >= lo) & (P.x < hi)]
        g = np.sign(D.e / D.m + D.et / D.m)
        aa, bb = terms(g * D.e / D.m, g * D.et / D.m)
        E = D.assign(a=aa, b=bb)
        d = D[D.zt.abs() > 3.3]
        print(
            f"{n:16s}{line(d):28s}{line(D[D.zt.abs() > 5]):28s}{line(E[(D.z.abs() > 3.3)]):28s}{line(E[(E.a + E.b) > 5]):28s}{(d.e / d.et).median():.2f}"
        )
