"""Reads the dose of every group of a trial from the words of its title and description.

`read_doses` is the way in. It gets all groups of an outcome and returns the placebo group, the dose of each group, the unit and
how the doses were read, or None and the reason. Groups count as doses of one medicine only if their descriptions are identical
once amounts and times per day are taken out.
"""

import collections
import re
import unicodedata

import numpy as np


# ---------- amounts and times per day ----------
UNIT = {
    "milligram": "mg",
    "milligrams": "mg",
    "mgs": "mg",
    "µg": "mcg",
    "μg": "mcg",
    "ug": "mcg",
    "microgram": "mcg",
    "micrograms": "mcg",
    "mcgs": "mcg",
    "mcg": "mcg",
    "mg": "mg",
    "g": "g",
    "gm": "g",
    "gram": "g",
    "grams": "g",
    "ng": "ng",
    "kg": "kg",
    "iu": "u",
    "units": "u",
    "unit": "u",
    "u": "u",
    "miu": "mu",
    "mu": "mu",
    "million units": "mu",
    "ml": "ml",
    "%": "%",
    "percent": "%",
    "ppm": "ppm",
    "nmol": "nmol",
    "mmol": "mmol",
    "meq": "meq",
    "pfu": "pfu",
    "billion cfu": "cfu",
    "cfu": "cfu",
    "mci": "mci",
    "mbq": "mbq",
    "kbq": "kbq",
    "ir": "ir",
    "bau": "bau",
    "sq-u": "squ",
    "sq-hdm": "squ",
    "sq-t": "squ",
    "elisa units": "u",
}

SCALE = {"mcg": ("mg", 1e-3), "g": ("mg", 1e3), "ng": ("mg", 1e-6), "mu": ("u", 1e6)}

NUMU = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?)\s*-?\s*("
    + "|".join(sorted((re.escape(k) for k in UNIT if k != "kg"), key=len, reverse=True))
    + r")((?:\s*/\s*(?:kg|m2|m\^2|m²|day|d|hr|h|hour|24h|24 h|week|wk|month|ml|g|dose|actuation|inhalation|injection|cm2|cm\^2|eye|puff|spray|tablet|capsule|min))*)(?![a-z0-9])",
    re.I,
)

F = [
    (r"every\s*(?:other day|2 days|48 hours)|alternate days?|\bqod\b|\bq48h\b|every second day", 0.5),
    (r"(?:three|3)\s*(?:times|x)\s*(?:a|per|each|every)?\s*-?week(?:ly)?|thrice weekly|\btiw\b|3x/week", 3 / 7),
    (r"(?:twice|two times|2 times|2x)\s*(?:a|per|each)?\s*-?week(?:ly)?|\bbiw\b", 2 / 7),
    (
        r"every\s*(?:other week|2 weeks|two weeks|14 days|2 wks?)|\bbi-?weekly\b|\bq ?2 ?w(?:ks?|eeks?)?\b|\be2w\b|\beow\b|fortnightly",
        1 / 14,
    ),
    (r"every\s*(?:3|three) weeks|\bq ?3 ?w(?:ks?|eeks?)?\b|every 21 days", 1 / 21),
    (
        r"every\s*(?:4|four) weeks|\bq ?4 ?w(?:ks?|eeks?)?\b|every 28 days|\bmonthly\b|once (?:a|per|every) month|every month|\bqm\b|\bq1m\b|\bqmt\b",
        1 / 28,
    ),
    (r"every\s*(?:6|six) weeks|\bq ?6 ?w\b", 1 / 42),
    (r"every\s*(?:8|eight) weeks|\bq ?8 ?w(?:ks?|eeks?)?\b|every (?:2|two|other) months?|\bq2m\b", 1 / 56),
    (r"every\s*(?:12|twelve|13) weeks|\bq ?1[23] ?w(?:ks?|eeks?)?\b|every (?:3|three) months|quarterly|\bq3m\b", 1 / 84),
    (r"every\s*(?:24|26) weeks|\bq ?2[46] ?w\b|every (?:6|six) months|\bq6m\b", 1 / 182),
    (r"every\s*(?:48|52) weeks|once yearly|annually|every 12 months|\bq52w\b", 1 / 364),
    (
        r"(?:once|one time|1 time|1x)?\s*(?:a|per|each|every)?\s*-?\bweek(?:ly)\b|once (?:a|per|every|each) week|every week|\bqw\b|\bq1w\b|once per week|every 7 days|/week\b|/wk\b",
        1 / 7,
    ),
    (r"(?:four|4)\s*(?:times|x)\s*(?:a|per|each)?\s*-?da(?:y|ily)|\bqid\b|\bq\.i\.d\.?|\bq ?6 ?h\b|every (?:6|six) hours", 4),
    (
        r"(?:three|3)\s*(?:times|x)\s*(?:a|per|each)?\s*-?da(?:y|ily)|thrice daily|thrice a day|\btid\b|\bt\.i\.d\.?|\bq ?8 ?h\b|every (?:8|eight) hours|3x daily",
        3,
    ),
    (
        r"(?:twice|two times|2 times|2x)\s*(?:a|per|each)?\s*-?\s*da(?:y|ily)|\bbid\b|\bb\.i\.d\.?|\bq ?12 ?h(?:rs?|ours?)?\b|every (?:12|twelve) hours|twice-daily",
        2,
    ),
    (
        r"(?:once|one time|1 time|single|1x)\s*(?:a|per|each|every)?\s*-?\s*da(?:y|ily)|\bqd\b|\bq\.d\.?|\bod\b|\bq ?24 ?h\b|every day|each day|every 24 hours|once-daily|\bqam\b|\bqpm\b|\bqhs\b|\bdaily\b|per day|a day\b",
        1,
    ),
]

F = [(re.compile(p, re.I), v) for p, v in F]

WORDN = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "eight": "8", "ten": "10"}


def norm(t):
    t = unicodedata.normalize("NFKC", t or "").replace("μ", "µ").replace("\\^", "^").replace("×", "x")
    t = re.sub(r"[®™©]|\((?:r|tm)\)", "", t, flags=re.I)
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)
    t = re.sub(r"(?<=\d),(?=\d{1,2}(?!\d))", ".", t)
    t = re.sub(r"(?<![\d.])\.(?=\d)", "0.", t)
    t = re.sub(r"\bmilligrams?\b", "mg", t, flags=re.I)
    t = re.sub(r"\bmicrograms?\b", "mcg", t, flags=re.I)
    t = re.sub(
        r"(mg|mcg|µg|ug|g|units?|iu|u|ng|ml)\s*(?:per|/)\s*(kg|m2|m\^2|m²|day|dose|week|hour|h|ml|actuation|kilogram)\b",
        r"\1/\2",
        t,
        flags=re.I,
    )
    t = re.sub(r"/kilogram", "/kg", t, flags=re.I)
    t = re.sub(r"\s+", " ", t)
    return t.strip()


def amounts(t):
    o = []
    for m in NUMU.finditer(t):
        v = float(m.group(1))
        u = UNIT[m.group(2).lower()]
        p = (
            re.sub(r"\s", "", m.group(3).lower())
            .replace("m^2", "m2")
            .replace("m²", "m2")
            .replace("/d", "/day")
            .replace("/dayay", "/day")
            .replace("/hour", "/h")
            .replace("/hr", "/h")
        )
        if u in SCALE:
            u, k = SCALE[u]
            v *= k
        o.append((v, u + p, m.start(), m.end()))
    return o


UPCODE = re.compile(r"\b[A-Z]{2,5}[- ]?\d{3,6}\b")


def isrange(t):
    return bool(RANGE.search(UPCODE.sub(" X ", t)))


def freqs(t):
    o = []
    s = t
    for p, v in F:
        for m in p.finditer(s):
            o.append((v, m.start()))
        s = p.sub(lambda m: " " * len(m.group()), s)
    return o, s


RANGE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:mg|mcg|µg|g|u|iu|%)?\s*(?:-|–|—|/|to|or|and|,|&|then|->|→|\bup to\b)\s*\d+(?:\.\d+)?\s*(?:mg|mcg|µg|ug|g\b|units?|iu|%)",
    re.I,
)

FLEX = re.compile(
    r"flexib|titrat|escalat|\bup to\b|maximum|\bmax\b|optimi[sz]ed|ascending|adjust|as tolerated|starting|induction|loading|taper|step-?up|increas",
    re.I,
)

POOL = re.compile(r"\b(?:pooled|combined|all|total|overall|any dose|any|either|both|collapsed|entire)\b", re.I)

SEQ = re.compile(
    r"\bthen\b|followed by|->|→|\bswitch|cross-?over to|\bto\s+(?:placebo|active)|placebo\s*/\s*\w|\w\s*/\s*placebo|placebo\s*(?:-|–|to)\s*(?=[a-z]*\d)|re-?randomi|withdrawal|open-?label ext|delayed",
    re.I,
)

LATER = re.compile(
    r"follow[- ]?up|post-?\s?treatment|post-?dosing|extension|\bole\b|\blte\b|open[- ]label|roll-?over|long[- ]term|off[- ]treatment|wash-?out|run-?in|lead-?in|retreat|re-treat|non-?randomi|not randomi|screen fail|escape|rescue|non-?responder|safety period|continuation",
    re.I,
)  # groups of later, not randomised periods

PLA = re.compile(r"\bplacebos?\b|\bvehicle\b|\bsham\b|\bpbo\b|\bplb\b|\bplacebo-?matching\b|\bpcb\b", re.I)

ORD = re.compile(
    r"\b(arm|group|grp|cohort|part|stage|sequence|regimen|panel|period|step|study|treatment|substudy|sub-study|level|segment|phase|stratum|age)\s*[:\-#]?\s*(?:[ivx]{1,4}|[a-z]|\d{1,2}[a-z]?)\b\s*[:\-.)]?",
    re.I,
)

STOP = set(
    "a an the of in on at with and or for by to from per as is are was were be been received receive receives receiving administered administration given take taking took participants participant patients patient subjects subject who that which group groups arm arms treatment treatments treated dose doses dosage dosing dosed level mg mcg low lower lowest medium mid middle moderate high higher highest intermediate max maximum strength double blind double-blind randomized randomised orally oral po tablet tablets capsule capsules x total equivalent study drug active experimental same matching via during only daily each every once".split()
)

CODE = re.compile(r"\b(?=[a-z0-9\-]*\d)(?=[a-z0-9\-]*[a-z])[a-z][a-z0-9]*(?:-[a-z0-9]+)*\b|\b[a-z]{2,5} \d{3,6}\b", re.I)


def skeleton(t, strict):
    """the words of a text without its amounts and times per day; code names of test drugs keep their numbers"""
    _, s = freqs(t)
    b = list(s)
    for v, u, i, j in amounts(t):
        b[i:j] = " " * (j - i)
    s = "".join(b).lower()
    s = re.sub(r"\([^a-z0-9]*\)", " ", s)
    if not strict:
        s = ORD.sub(" ", s)
    codes = sorted(set(re.sub(r"[^a-z0-9]", "", c) for c in CODE.findall(s)))
    s = CODE.sub(" ", s)
    nums = re.findall(r"\d+(?:\.\d+)?", s) if strict else []
    w = [q for q in re.findall(r"[a-z][a-z\-']+", s) if q.strip("-") not in STOP]
    return " ".join(w) + "|" + " ".join(codes) + "|" + " ".join(nums)


def one(t):
    """amounts and times per day of one text: list of (value, unit), times per day or None"""
    A = list(dict.fromkeys((round(v, 9), u) for v, u, _, _ in amounts(t)))
    f = sorted(set(v for v, _ in freqs(t)[0]))
    return A, (f[0] if len(f) == 1 else (None if not f else -1))


def read_doses(G):
    """G: list of (id,title,description). Returns placebo id, {id:dose}, unit, how it was read, drug words; or None and the reason"""
    T = [(i, norm(t), norm(d)) for i, t, d in G]
    P = []
    A = []
    if any(not LATER.search(t) for _, t, _ in T):
        T = [q for q in T if not LATER.search(q[1])]
    for i, t, d in T:
        if PLA.search(t) and not SEQ.search(t):
            P.append(i)
        elif (
            not PLA.search(t)
            and re.fullmatch(r"(?:group|arm|cohort)?\s*[\w]{0,3}\.?:?|control(?: group| arm)?|no treatment|inactive.*", t.lower())
            and PLA.search(d)
            and not amounts(PLA.sub(" ", d))
        ):
            P.append(i)
        elif not SEQ.search(t) and not POOL.search(t):
            A.append((i, t, d))
    if not P:
        return None, "no placebo group"
    if len(A) < 2:
        return None, "one active group"
    best = None
    for strict in (False,) if len(P) == 1 else (True,):
        for how in ("title", "description"):
            S = collections.defaultdict(list)
            for i, t, d in A:
                x = t if how == "title" else t + " . " + d
                if isrange(t) or FLEX.search(t):
                    continue
                a, f = one(x)
                if not a:
                    continue
                S[(skeleton(x, strict), len(a), tuple(u for _, u in a))].append((i, [v for v, _ in a], f, t, d))
            for key, L in S.items():
                if len(L) < 2:
                    continue
                M = np.array([v for _, v, _, _, _ in L], float)
                var = [k for k in range(M.shape[1]) if M[:, k].max() > M[:, k].min() * 1.0001 or M[:, k].min() == 0]
                fr = [f for _, _, f, _, _ in L]
                if how == "title" and any(f is None for f in fr):  # times per day may stand in the description only
                    fr = [f if f is not None else one(d)[1] for (_, _, f, _, d) in L]
                same = len(set(fr)) == 1
                if not same and (None in fr or -1 in fr):
                    continue
                q = np.array([1.0] * len(L) if same else fr)
                if not var and same:
                    continue
                if var:
                    k = var[0]
                    base = M[:, k]
                    if base.min() <= 0:
                        continue
                    if M[:, var].min() <= 0 or any(np.abs(M[:, j] / M[:, j].max() - base / base.max()).max() > 0.02 for j in var):
                        continue
                    const = [j for j in range(M.shape[1]) if j not in var]
                else:
                    base = M[:, 0]
                    const = []
                    k = 0
                back = "none"
                if const:  # a second, constant amount: accepted only if the placebo group has it too
                    pt = " ".join(t + " " + d for i, t, d in T if i in P)
                    pa = [(round(v, 6), u) for v, u, _, _ in amounts(pt)]
                    tt = [(round(v, 6), u) for v, u, _, _ in amounts(L[0][3])]
                    miss = [c for c in ((round(float(M[0, j]), 6), key[2][j]) for j in const) if c not in pa]
                    if any(c in tt for c in miss):
                        continue
                    back = "unmatched" if miss else "matched"
                D = {i: float(b * w) for (i, _, _, _, _), b, w in zip(L, base, q)}
                if len(set(round(v, 9) for v in D.values())) < 2:
                    continue
                c = dict(
                    D=D,
                    unit=key[2][k],
                    how=how,
                    skel=key[0],
                    back=back,
                    freq=(fr[0] if same else 0),
                    strict=strict,
                    flex=any(bool(FLEX.search(d)) for _, _, _, _, d in L),
                )
                if best is None or len(D) > len(best["D"]):
                    best = c
            if best:
                break
        if best:
            break
    if not best:
        return None, "doses not readable"
    if len(P) > 1:  # several placebo groups: the pooled one, or the one described in the same words
        q = [i for i, t, _ in T if i in P and POOL.search(t)]
        if len(q) == 1:
            P = q
        else:
            s0 = best["skel"]
            w = []
            for i, t, d in T:
                if i in P:
                    s = skeleton(PLA.sub(" ", t) if best["how"] == "title" else PLA.sub(" ", t + " . " + d), True)
                    a, b = (
                        set(s.split("|")[0].split()) | set(s.split("|")[2].split()),
                        set(s0.split("|")[0].split()) | set(s0.split("|")[2].split()),
                    )
                    w.append((len(a ^ b), i))
            w.sort()
            if len(w) > 1 and w[0][0] == w[1][0]:
                return None, "several placebo groups"
            P = [w[0][1]]
    best["P"] = P[0]
    return best, None
