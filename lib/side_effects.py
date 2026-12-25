"""Common side effects by name, and extra people over placebo with an event at each dose.

GROUPS: side effect -> terms of the tables of adverse events that count for it. SICK: side effect -> illnesses of which it is a
symptom; it is not counted in trials of these.
"""

import numpy as np
import pandas as pd

import share_kept

GROUPS = {
    "nausea": r"^nausea$",
    "vomiting": r"^vomiting$|^emesis$",
    "diarrhoea": r"^diarrh(o)?ea",
    "constipation": r"^constipation$",
    "dry mouth": r"^dry mouth$|^xerostomia$",
    "stomach pain, indigestion": r"^abdominal pain|^dyspepsia$|^abdominal discomfort$|^abdominal distension$|^flatulence$",
    "less appetite": r"^decreased appetite$|^anorexia$|^appetite decreased$",
    "dizziness": r"^dizziness",
    "sleepiness": r"^somnolence$|^sedation$|^sleepiness$|^hypersomnia$|^lethargy$",
    "tiredness": r"^fatigue$|^asthenia$|^tiredness$",
    "sleeplessness": r"^insomnia$|^initial insomnia$|^middle insomnia$",
    "headache": r"^headache$",
    "itching, rash": r"^pruritus|^rash|^urticaria$",
    "skin at the injection": r"injection site|infusion site|application site",
    "swelling of legs": r"^o?edema peripheral$|^peripheral o?edema$|^peripheral swelling$",
    "tremor, restlessness": r"^tremor$|^akathisia$|^extrapyramidal",
    "blurred sight": r"^vision blurred$|^blurred vision$",
    "sweating, flushing": r"^hyperhidrosis$|^flushing$|^hot flush",
    "low blood pressure, fainting": r"hypotension|^syncope$|^presyncope$",
    "low blood sugar": r"hypoglyc",
}

SICK = {
    "nausea": r"nausea|vomit|gastropar|migraine|dyspeps",
    "vomiting": r"nausea|vomit|gastropar|migraine",
    "diarrhoea": r"diarrh|bowel|colitis|crohn|cholera|difficile|carcinoid|opioid.*withdraw",
    "constipation": r"constipat|bowel",
    "dry mouth": r"mouth|sjogren|sjögren|xerost",
    "stomach pain, indigestion": r"dyspeps|reflux|gastr|bowel|colitis|crohn|constipat|ulcer|pancrea|endometrio|dysmenorr",
    "less appetite": r"obes|overweight|cachex|anorex",
    "dizziness": r"vertigo|dizz|orthostat|menier",
    "sleepiness": r"narcol|sleep|insomn|somnol|apnea",
    "tiredness": r"fatigue|anemi|anaemi|asthen|multiple scler|cancer|neoplas",
    "sleeplessness": r"insomn|sleep|depress|menopaus|hot flash",
    "headache": r"headache|migraine|pain|hypertens",
    "itching, rash": r"prurit|urticar|dermat|eczema|psoria|itch|rash|acne|rosacea|allerg|cholang|cholesta",
    "skin at the injection": r"^$",
    "swelling of legs": r"edema|oedema|heart failure|nephro",
    "tremor, restlessness": r"tremor|parkins|restless|dystoni",
    "blurred sight": r"eye|macul|ocul|glauc|uveit|retin",
    "sweating, flushing": r"hyperhid|menopaus|hot flash|vasomotor|rosacea",
    "low blood pressure, fainting": r"hypotens|syncop|shock",
    "low blood sugar": r"^$",
}

SIDE = None


def against_highest_dose(Q, what):
    """one line per trial and lower dose: extra people with an event over placebo, in standard errors, there and at the highest dose"""
    global SIDE
    if SIDE is None:
        SIDE = share_kept.side_by_side()
    Q = Q[(Q.what == what) & Q.nct.isin(SIDE) & (Q.back != "unmatched") & (Q.n1 >= 10) & (Q.n0 >= 10) & (Q.e1 <= Q.n1) & (Q.e0 <= Q.n0)]
    L = []
    for n, D in Q.groupby("nct"):
        d = D.groupby("dose", as_index=False).first()
        if len(d) < 2:
            continue
        t = d.iloc[-1]
        p0 = t.e0 / t.n0
        pt = t.e1 / t.n1
        N = d.n1.sum() + t.n0
        pm = (d.e1.sum() + t.e0 + 0.5) / (N + 1)
        sd = np.sqrt(pm * (1 - pm))
        for q in d.iloc[:-1].itertuples():
            w = 1 / np.sqrt(0.5 * (1 / q.n1 + 1 / t.n1) + 1 / t.n0) / sd
            L.append(
                (
                    n,
                    q.dose / t.dose,
                    (q.e1 / q.n1 - p0) * w,
                    (pt - p0) * w,
                    q.e1,
                    q.n1,
                    t.e1,
                    t.n1,
                    t.e0,
                    t.n0,
                    t.dose,
                    q.dose,
                    t.unit,
                    q.arm,
                    t.arm,
                )
            )
    return pd.DataFrame(L, columns="nct x a b el nl et nt e0 n0 dtop dlow unit low top".split())
