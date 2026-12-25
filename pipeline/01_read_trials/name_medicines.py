"""Which medicine was given in different doses in each trial, and is it approved in the United States?

Reads   data/derived/trials.pkl, effects.pkl and harms.pkl; data/raw/register/; data/raw/fda/drugsatfda.zip
Writes  data/derived/medicines.pkl
Paper   Methods, Approved doses
"""

import collections
import csv
import gzip
import io
import json
import pathlib
import re
import sys
import zipfile
from multiprocessing import Pool

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, FDA_PRODUCTS, REGISTER
import group_doses
from medicine_names import base


def fda():
    z = zipfile.ZipFile(FDA_PRODUCTS)
    rd = lambda n: list(csv.DictReader(io.TextIOWrapper(z.open(n), encoding="latin-1"), delimiter="\t", quoting=csv.QUOTE_NONE))
    P = rd("Products.txt")
    G = {}
    BR = {}
    for p in P:
        a = (p["ActiveIngredient"] or "").strip()
        if not a or ";" in a:
            continue
        b = base(a)
        if len(b) < 4:
            continue
        d = G.setdefault(b, dict(forms=collections.Counter(), strength=set(), brand=set()))
        d["forms"][p["Form"]] += 1
        d["strength"].add((p["Strength"] or "")[:40])
        br = (p["DrugName"] or "").lower().strip()
        d["brand"].add(br)
        if len(br) >= 5 and br != b:
            BR.setdefault(br, set()).add(b)
    return G, {k: next(iter(v)) for k, v in BR.items() if len(v) == 1}


def names(p):
    o = []
    for x in json.load(gzip.open(p, "rt")):
        ps = x["protocolSection"]
        ai = ps.get("armsInterventionsModule", {})
        I = [
            (i.get("name", ""), i.get("type", ""), i.get("otherNames", []), (i.get("description") or "")[:300])
            for i in ai.get("interventions", [])
        ]
        o.append((ps["identificationModule"]["nctId"], I))
    return o


if __name__ == "__main__":
    G, BR = fda()
    print(len(G), "single medicines approved in the US,", len(BR), "brand names")
    T = pd.read_pickle(DERIVED / "trials.pkl").set_index("nct")
    E = pd.read_pickle(DERIVED / "effects.pkl")
    Q = pd.read_pickle(DERIVED / "harms.pkl")
    want = sorted(set(E.nct) | set(Q.nct))
    arms = collections.defaultdict(set)
    for n, a in list(zip(E.nct, E.arm)) + list(zip(Q.nct, Q.arm)):
        arms[n].add(a)
    with Pool(8) as p:
        N = dict(q for L in p.imap(names, sorted(REGISTER.glob("p*.json.gz"))) for q in L)
    keys = sorted(G, key=len, reverse=True)
    BIG = re.compile(r"\b(" + "|".join(re.escape(k) for k in keys) + r")\b")
    BB = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(BR, key=len, reverse=True)) + r")\b")
    skip = {
        "placebo",
        "water",
        "oxygen",
        "alcohol",
        "dextrose",
        "glucose",
        "sodium",
        "menthol",
        "saline",
        "control",
        "urea",
        "air",
        "helium",
        "nitrogen",
        "lactose",
        "mannitol",
        "sorbitol",
    }

    def find(t):
        t = " " + re.sub(r"[^a-z0-9\-]+", " ", t.lower()) + " "
        f = [m for m in BIG.findall(t) if m not in skip]
        return list(dict.fromkeys(f or [BR[m] for m in BB.findall(t) if BR[m] not in skip]))

    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    CODE = re.compile(r"\b(?:[a-z]{2,8}[- ]?\d[\d,\-]{2,}[a-z0-9]*|[a-z]{3,5}[- ]\d{3,}[a-z]*)\b", re.I)
    SY = collections.defaultdict(collections.Counter)
    for I in N.values():  # code names: another trial of the register names the code and the medicine side by side
        for i in I:
            s = [i[0]] + list(i[2])
            f = set(m for x in s for m in find(x))
            c = set(norm(m) for x in s for m in CODE.findall(x) if not re.search(r"\d\s*(?:mg|mcg|ug|ml|iu)\b", m, re.I))
            if len(f) == 1 and group_doses.PLA.search(i[0]) is None:
                for q in c:
                    SY[q][next(iter(f))] += 1
    SY = {c: k.most_common(1)[0][0] for c, k in SY.items() if len(c) >= 5 and k.most_common(1)[0][1] >= 0.7 * sum(k.values())}
    print(
        len(SY),
        "code names decoded, for example",
        {k: SY[k] for k in ("cp690550", "ain457", "bi10773", "ly2951742", "bia91067", "amg334", "ly3298176") if k in SY},
    )
    find0 = find

    def find(t):
        f = find0(t)
        return f or list(dict.fromkeys(SY[c] for c in (norm(m) for m in CODE.findall(t)) if c in SY))

    L = []
    for n in want:
        A = " | ".join(sorted(arms[n]))
        I = [
            i
            for i in N.get(n, [])
            if not group_doses.PLA.search(i[0])
            and i[1] in ("DRUG", "BIOLOGICAL", "COMBINATION_PRODUCT", "DIETARY_SUPPLEMENT", "GENETIC", "OTHER")
        ]
        a = find(A)
        src = "arm"
        if len(a) != 1:
            w = set(re.findall(r"[a-z0-9\-]{4,}", A.lower()))
            J = [i for i in I if w & set(re.findall(r"[a-z0-9\-]{4,}", i[0].lower() + " " + " ".join(i[2]).lower()))] or (
                I if len(I) == 1 else []
            )
            b = list(dict.fromkeys(m for i in J for m in find(i[0] + " , " + " , ".join(i[2]))))
            src = "intervention"
            if len(b) != 1 and len(J) == 1:
                b = b or find(T.dmesh.get(n, "")) or find(J[0][3])
            if len(b) != 1 and not a and len(I) == 1:
                b = b or find(T.title.get(n, ""))
            a = a if len(a) > 1 and len(b) != 1 else b
        nm = I[0][0] if I else ""
        L.append(
            dict(
                nct=n,
                drug=a[0] if len(a) == 1 else "",
                several="|".join(a) if len(a) > 1 else "",
                src=src,
                first=nm[:60],
                arms=A[:200],
                all=" | ".join(i[0] for i in I)[:200],
                other=" | ".join(o for i in I for o in i[2])[:200],
            )
        )
    D = pd.DataFrame(L)
    D.to_pickle(DERIVED / "medicines.pkl")
    print(
        len(D),
        "trials; one approved medicine:",
        (D.drug != "").sum(),
        "; several:",
        (D.several != "").sum(),
        "; none found:",
        ((D.drug == "") & (D.several == "")).sum(),
    )
    print(D.drug[D.drug != ""].nunique(), "different approved medicines")
    print(D[D.drug != ""].src.value_counts().to_dict())
