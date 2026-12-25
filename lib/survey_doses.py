"""Doses that people take, from the purchases recorded by the Medical Expenditure Panel Survey 2024 (file HC-254A).

TOP: highest daily amount in mg that the US label recommends for any lasting use in adults. PEN: strengths and highest weekly
amounts of three injected medicines.
"""

import io
import zipfile

import numpy as np
import pandas as pd

from paths import SURVEY

# highest daily amount in mg, any adult use; medicines of this study taken lastingly as tablets or capsules by 25 or more people of the sample
TOP = dict(
    losartan=100,
    rosuvastatin=40,
    gabapentin=1800,
    escitalopram=20,
    meloxicam=15,
    montelukast=10,
    apixaban=10,
    empagliflozin=25,
    fluoxetine=80,
    duloxetine=120,
    valsartan=320,
    pregabalin=600,
    dapagliflozin=10,
    sitagliptin=100,
    pioglitazone=45,
    donepezil=23,
    aripiprazole=30,
    quetiapine=800,
    lisdexamfetamine=70,
    mirabegron=50,
    solifenacin=10,
    ticagrelor=180,
    linaclotide=0.29,
    dexlansoprazole=60,
    risperidone=16,
    ropinirole=24,
)

WORDS = dict(
    apixaban="5 mg (?:taken )?orally twice daily|5 mg taken orally twice",
    ticagrelor="90 mg twice daily",
    linaclotide="290 mcg",
    gabapentin="1800 mg|1,800 mg",
    risperidone="16 mg",
)  # how the label says it

PEN = {
    "semaglutide": [("OZEMPIC", {2 / 3: 0.5, 4 / 3: 1.0, 8 / 3: 2.0}, 2.0), ("WEGOVY", None, 2.4), ("RYBELSUS", None, 14.0)],
    "tirzepatide": [("MOUNJARO|ZEPBOUND", None, 15.0)],
    "dulaglutide": [("TRULICITY", None, 4.5)],
}  # an Ozempic pen of 2 mg in 3 ml gives 0.25 or 0.5 mg


def load():
    """all purchases of the year"""
    z = zipfile.ZipFile(SURVEY)
    D = pd.read_stata(
        io.BytesIO(z.open("h254a.dta").read()),
        convert_categoricals=False,
        columns="DUPERSID RXNAME RXDRGNAM RXQUANTY RXFORM RXSTRENG RXSTRUNT RXDAYSUP PERWT24F VARSTR VARPSU".split(),
    )
    D["g"] = D.RXDRGNAM.str.strip().str.lower()
    D["RXNAME"] = D.RXNAME.str.strip().str.upper()
    return D


def doses(D):
    """one line per person and medicine: usual dose relative to the highest approved dose (median over the days supplied)"""
    L = []
    for m, top in TOP.items():
        q = D[(D.g == m) & D.RXFORM.str.contains("TAB|CAP|TB|CP", na=False) & ~D.RXFORM.str.contains("TBPK", na=False)]
        s = pd.to_numeric(q.RXSTRENG, errors="coerce") * q.RXSTRUNT.map({"MG": 1.0, "MCG": 1e-3})
        k = (s > 0) & (q.RXQUANTY > 0) & (q.RXDAYSUP > 0) & (q.RXDAYSUP < 999)
        L.append(q.assign(m=m, x=(s * q.RXQUANTY / q.RXDAYSUP / top).where(k), w=q.RXDAYSUP.where(k)))
    for m, P in PEN.items():
        q = D[D.g.str.startswith(m)]
        for name, mp, top in P:
            p = q[q.RXNAME.str.contains(name)]
            r = p.RXSTRENG.astype(str).str.split("/")
            a = pd.to_numeric(r.str[0], errors="coerce")
            v = a / pd.to_numeric(r.str[1], errors="coerce") if mp else a
            v = v.map(lambda t: next((d for c, d in mp.items() if abs(t - c) < 0.02), np.nan)) if mp else v
            v = v.where(v > 0)
            L.append(p.assign(m=m, x=v / top, w=p.RXDAYSUP.where((p.RXDAYSUP > 0) & (p.RXDAYSUP < 999), 28.0).where(v.notna())))
    Q = pd.concat(L)
    o = []
    for (i, m), G in Q.groupby(["DUPERSID", "m"]):
        k = G[G.x.notna()].sort_values("x")
        x = k.x.values[np.searchsorted(k.w.cumsum().values, k.w.sum() / 2)] if len(k) else np.nan
        o.append((i, m, x, G.PERWT24F.iloc[0]))
    return pd.DataFrame(o, columns="id m x w".split())


def design(D):
    """weight, stratum and sampling unit of every person"""
    P = D.drop_duplicates("DUPERSID")[["DUPERSID", "PERWT24F", "VARSTR", "VARPSU"]].set_index("DUPERSID")
    return P


def ratio(U, y, P):
    """weighted share of the persons' medicines with y, and total number of people behind it; Taylor ranges"""
    T = pd.DataFrame(dict(id=U.id.values, a=U.w.values * np.asarray(y, float), b=U.w.values)).groupby("id").sum().reindex(P.index).fillna(0)
    r = T.a.sum() / T.b.sum()
    z = (T.a - r * T.b) / T.b.sum()
    se = []
    for v in (z, T.a):
        u = v.groupby([P.VARSTR, P.VARPSU]).sum()
        h = u.groupby(level=0).agg(["size", "var"])
        se.append(np.sqrt((h["size"] * h["var"]).fillna(0).sum()))
    return r, r - 1.96 * se[0], r + 1.96 * se[0]


def number(ids, P):
    """these people in millions of the population, with the interval"""
    v = P.PERWT24F.where(P.index.isin(set(ids)), 0.0)
    u = v.groupby([P.VARSTR, P.VARPSU]).sum()
    h = u.groupby(level=0).agg(["size", "var"])
    s = np.sqrt((h["size"] * h["var"]).fillna(0).sum())
    return v.sum() / 1e6, (v.sum() - 1.96 * s) / 1e6, (v.sum() + 1.96 * s) / 1e6
