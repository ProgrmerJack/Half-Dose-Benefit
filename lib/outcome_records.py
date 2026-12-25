"""Small readers for the outcome records of ClinicalTrials.gov: numbers, confidence levels, outcomes that are
measures of safety, and the time of an outcome in weeks.
"""

import math
import re

import numpy as np


# ---------- effects ----------
def num(s):
    try:
        v = float(str(s).replace(",", "").strip())
        return v if math.isfinite(v) else None
    except Exception:
        return None


Z = {80: 1.2816, 90: 1.6449, 95: 1.96, 95.1: 1.97, 97.5: 2.2414, 98: 2.3263, 98.3: 2.387, 99: 2.5758}


def zci(p):
    p = p or 95.0
    return Z.get(p) or (2.0 if 94.5 < p < 96 else None)


SAFE = re.compile(
    r"adverse|safety|toler|pharmacokin|\bauc|cmax|tmax|c\(?max|trough conc|plasma conc|serum conc|concentration[- ]time|concentration of (?!hemo|haemo)|clearance|half-life|discontinu|withdraw|anti-drug|\bada\b|immunogenic|vital sign|laboratory abnormal|electrocardiogram|\becg\b|\bqtc?|treatment-emergent|\bteae|\bsae|dose[- ]limiting|exposure|compliance|abnormal|receptor occupancy|suicid",
    re.I,
)


def weeks(s):
    """latest time named in the time frame of an outcome, in weeks"""
    U = {"day": 1 / 7, "week": 1, "wk": 1, "month": 4.345, "year": 52.18, "hour": 1 / 168, "hr": 1 / 168}
    s = s.lower()
    v = [float(a) * U[b] for a, b in re.findall(r"(\d+(?:\.\d+)?)\s*-?\s*(day|week|wk|month|year|hour|hr)", s)] + [
        float(b) * U[a] for a, b in re.findall(r"(day|week|month|year|hour)s?\s*(\d+(?:\.\d+)?)", s)
    ]
    return max(v) if v else np.nan
