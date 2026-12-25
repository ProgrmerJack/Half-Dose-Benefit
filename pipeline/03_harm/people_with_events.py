"""People with any adverse event, with a serious one, who stopped treatment or died: extra over placebo at a lower dose, as a share of the
extra at the highest dose. No trial is chosen by its result.

Reads   data/derived/harms.pkl
Writes  nothing; prints the shares
Paper   background to Main text, Side effects fall faster
"""

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED
import share_kept
from side_effects import against_highest_dose

if __name__ == "__main__":
    Q = pd.read_pickle(DERIVED / "harms.pkl")
    for what in ("any event", "serious event", "stopped, side effects", "stopped, no effect", "death"):
        P = against_highest_dose(Q, what)
        T = P.drop_duplicates("nct")
        print(
            f"\n{what}: {len(T)} trials, {int(T.nt.sum() + T.n0.sum())} people at top dose and placebo; placebo {100 * T.e0.sum() / T.n0.sum():.2f} %, top dose {100 * T.et.sum() / T.nt.sum():.2f} %; extra at the top dose, trials alike: {100 * (T.et / T.nt - T.e0 / T.n0).mean():.2f} points, z of the sum {T.b.sum() / np.sqrt(len(T)):.1f}"
        )
        for lo, hi, n in share_kept.BINS:
            D = P[(P.x >= lo) & (P.x < hi)]
            if D.nct.nunique() >= 30:
                print(f"   {n:16s}{share_kept.line(D)}")
