"""Recomputes every number that the paper reports, in the words of the paper, and the Extended Data tables.

Reads   data/derived/; data/readings/; results/
Writes  docs/FINDINGS.md (the statements) and results/extended_data_tables.md
Paper   all sections; Extended Data Tables 1 to 7
"""

import gzip
import json
import pathlib
import platform
import re
import sys

import numpy as np
import pandas as pd
import scipy

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import DERIVED, DOCS, LABELS, READINGS, RESULTS
import approved
import direct_comparison
import dose_curves
import forecast_sets
import label_doses
import medicine_names
import share_kept
import side_effects
import survey_doses
import trial_readings

FINDINGS = """# Reported numbers

Every number that the paper reports, recomputed from the files in `results/` and `data/derived/` in the words of the paper. Written by
`pipeline/06_tables_and_reported_numbers/reported_numbers.py`; not to be edited by hand.

| | Result | In the words of the paper |
|---|---|---|
"""
rd = lambda n: pd.read_pickle(DERIVED / n)
T = rd("trials.pkl").set_index("nct")
M = rd("highest_dose.pkl")
B = rd("approved_dose.pkl")
S = B[B.zt.abs() > 3.3]
X, Y = rd("side_effects.pkl"), rd("approved_dose_side_effects.pkl")
A = approved.approved_doses()
D = rd("medicines.pkl").set_index("nct").drug
Q = rd("harms.pkl")
DI = pd.read_csv(RESULTS / "deaths_and_serious_events.csv").set_index(["what", "group"])
AT = pd.read_csv(RESULTS / "medicines.csv").set_index("medicine")
mix = np.loadtxt(RESULTS / "curve_of_all_medicines.txt")
people = lambda n: int(T.n.reindex(pd.unique(n)).sum())
cut = lambda P, lo, hi: P[(P.x >= lo) & (P.x < hi)]
p0 = lambda v: f"{100 * v:.0f}"
ci = lambda D: (lambda s: f"{p0(s[0])}% ({p0(s[1])}–{p0(s[2])}%")(share_kept.share(D))
plain = lambda D: (lambda s: f"{p0(s[0])}%, {p0(s[1])}–{p0(s[2])}%")(share_kept.share(D))
U = B
half = cut(S, 0.42, 0.6)
one = set(A.index[(A.usual / A.amount) > 0.99])
fa = medicine_names.first_approval()
late = S.nct.map(T.start) > S.nct.map(A.drug).map(fa)
W = half.assign(m=D.reindex(half.nct).values, p=half.zt.abs()).sort_values("p", ascending=False).drop_duplicates("m")
L = []
add = lambda n, s: L.append((n, s))


def r2(w, k):
    d = DI.loc[(w, k)]
    return d, f"{d.ratio:.2f} times ({d.lo:.2f}–{d.hi:.2f})", f"({d.ratio:.2f}, {d.lo:.2f}–{d.hi:.2f})"


# ---- approved dose
add(
    "abstract, half",
    f"four-fifths of the benefit ({p0(share_kept.share(half)[0])}%; 95% confidence interval, {p0(share_kept.share(half)[1])}–{p0(share_kept.share(half)[2])}%; {half.nct.nunique()} randomized trials of {D.reindex(half.nct.unique()).nunique()} medicines)",
)
add("trials", f"In {S.nct.nunique()} trials of {D.reindex(S.nct.unique()).nunique()} medicines, with {people(S.nct):,} participants")
add("half", f"{ci(half)}; {half.nct.nunique()} trials of {D.reindex(half.nct.unique()).nunique()} medicines)")
add("third", "A third of the dose kept " + ci(cut(S, 0.29, 0.42)))
add("quarter", "a quarter " + ci(cut(S, 0.22, 0.29)))
add("tenth to fifth", "a tenth to a fifth still " + ci(cut(S, 0.075, 0.22)))
u = cut(U, 0.42, 0.6)
add("half, none chosen", f"{ci(u)}) in all {u.nct.nunique()} trials that tested half")
add("one trial a medicine", ci(W) + ") with a single trial for each medicine")
add("one recommended dose", "where the label recommends one dose only, half of it kept " + ci(half[half.nct.isin(one)]))
STDM = pd.read_csv(RESULTS / "conventional_meta_analysis.csv")
cst = lambda r: f"{p0(r.share)}% ({p0(r.lo)}–{p0(r.hi)}%)"
add("meta-analysis", f"{cst(STDM.iloc[0])} in a conventional random-effects meta-analysis")
MA = pd.read_csv(RESULTS / "checks.csv").set_index("check")
mr = lambda r: f"{p0(r.share)}% ({p0(r.lo)}–{p0(r.hi)}%)"
blind = lambda n: int(T["mask"].reindex(pd.unique(n)).isin(["DOUBLE", "TRIPLE", "QUADRUPLE"]).sum())
add(
    "double-blind, exact label dose",
    f"Of the {half.nct.nunique()} trials, {blind(half.nct)} were double-blind and {int(MA.trials['Dose exactly that of the label'])} gave exactly the dose of the label",
)
assert (
    MA.share[
        ["No titration in the description of the trial", "No loading or induction dose in the description"]
        + [k for k in MA.index if k.startswith("Without ")]
    ]
    - share_kept.share(half)[0]
).abs().max() < 0.011
add(
    "half as often",
    f"given half as often, it kept {p0(MA.share['Highest dose tested, same amount given half as often'])}% ({p0(MA.lo['Highest dose tested, same amount given half as often'])}–{p0(MA.hi['Highest dose tested, same amount given half as often'])}%; {int(MA.trials['Highest dose tested, same amount given half as often'])} trials)",
)
add(
    "rescue",
    f"{mr(MA.loc['Highest dose tested, rescue treatment or imputation mentioned'])} in trials that mention rescue treatment or imputed values and {mr(MA.loc['Highest dose tested, neither mentioned'])} in the others",
)
q = cut(S[late], 0.42, 0.6)
add("after approval", f"in the {q.nct.nunique()} trials that began after the medicine had been approved, half the dose kept {ci(q)}")
q = cut(S, 1.75, 2.5)
add("double", f"Twice the dose achieved {ci(q)}; {q.nct.nunique()} trials)")
add("three to five times", "three to five times the dose " + ci(cut(S, 2.5, 6)))
s = share_kept.share(cut(S, 1.75, 2.5))
add("double, gain", f"the trials show {100 * (s[0] - 1):.0f}% (−{100 * (1 - s[1]):.0f} to {100 * (s[2] - 1):.0f}%)")
# ---- highest dose tested
add("main set", f"In {M.nct.nunique()} trials with {people(M.nct):,} participants")
add("half, highest", "half of the highest dose kept " + ci(cut(M, 0.42, 0.58)))
add("quarter, highest", "a quarter " + ci(cut(M, 0.22, 0.29)))
add("tenth, highest", "a tenth " + ci(cut(M, 0.075, 0.15)))
add("twentieth", "a twentieth " + ci(cut(M, 0.02, 0.075)))
F = M[M.kind.isin(["felt", "event"])]
K = M[M.kind == "measured"]
add("felt", f"({plain(cut(F, 0.42, 0.58))})")
add("measured", f"({plain(cut(K, 0.42, 0.58))})")
add(
    "felt and measured at a tenth",
    f"({p0(share_kept.share(cut(F, 0.075, 0.15))[0])}% against {p0(share_kept.share(cut(K, 0.075, 0.15))[0])}% at a tenth",
)
z = share_kept.cost_of_halving(cut(M, 0.04, 0.9), np.random.default_rng(4))
add("each halving", f"{z[0]:.1f} percentage points ({z[1]:.1f}–{z[2]:.1f})")
R = rd("second_program.pkl")
gg = np.sign(R.vt)
ss = (R.s + R.st) / 2
R["a"], R["b"] = share_kept.terms(gg * R.v / ss, gg * R.vt / ss)
add("second program", "found " + ci(cut(R[np.abs(R.vt / R.st) > 3.3], 0.42, 0.58)))
h = rd("serious_outcomes.pkl").sort_values("type").drop_duplicates(["nct", "x"])
h = cut(h, 0.42, 0.58)
hz = share_kept.share(h, n=1000)
add(
    "hard outcomes",
    f"half of the highest dose kept {p0(hz[0])}% ({p0(hz[1])}–{p0(hz[2])}%; {h.nct.nunique()} trials, used whatever their result)",
)
FI = pd.read_csv(RESULTS / "fields.csv").set_index("field")
w = 1 / FI.se**2
mu = (w * FI.half).sum() / w.sum()
qq = (w * (FI.half - mu) ** 2).sum()
tau = max(0, (qq - len(FI) + 1) / (w.sum() - (w**2).sum() / w.sum())) ** 0.5
add(
    "fields",
    f"between {p0(FI.half.min())}% (blood and kidneys) and {p0(FI.half.max())}% (lungs) in {len(FI) - 1} fields, with {p0(FI.half['Other'])}% in all other illnesses together",
)
add("abstract, fields", f"varied little between {len(FI) - 1} fields of medicine")
add("spread of fields", f"only {100 * tau:.1f} percentage points")
add("Q", f"Q = {qq:.1f} on {len(FI) - 1}")
G = pd.read_csv(RESULTS / "subgroups.csv").set_index("group")
v = lambda k: p0(G.half[k])
gv = lambda k: f"{v(k)}% ({p0(G.lo[k])}–{p0(G.hi[k])}%)"
add(
    "length",
    f"{gv('Main outcome within 4 weeks')} when the main outcome was measured within 4 weeks and {gv('After more than 26 weeks')} when it was measured after more than 26",
)
add("long trials", f"only {int(G.trials['After more than 26 weeks'])} of the {cut(M, 0.42, 0.58).nct.nunique()} trials with half the dose")
TI = pd.read_csv(RESULTS / "early_and_late.csv").set_index("group")
r = TI.loc["full dose clearly works"]
add(
    "early and late",
    f"In the {int(r.trials)} trials that reported the same benefit more than once up to their main time point, half the dose kept {p0(r.early)}% of it at first (median, week {r.week1:.0f}) and {p0(r.late)}% at last (week {r.week2:.0f}",
)
r = TI.loc["last time 24 weeks or later"]
mi = lambda x: f"{100 * x:.0f}".replace("-0", "0").replace("-", "−")
add(
    "late, long",
    f"In the {int(r.trials)} that reported the same benefit early and again after 24 weeks or more, the share kept fell from {p0(r.early)}% to {p0(r.late)}% (change {mi(r.change)} points, {mi(r.c_lo)} to {mi(r.c_hi)})",
)
r, r2_ = TI.loc["none chosen"], TI.loc["none chosen, last time 24 weeks or later"]
add(
    "early and late, none chosen",
    f"the change was {mi(r.change)} points ({mi(r.c_lo)} to {mi(r.c_hi)}; {int(r.trials)} trials), and {mi(r2_.change)} points ({mi(r2_.c_lo)} to {mi(r2_.c_hi)}; {int(r2_.trials)} trials)",
)
add(
    "subgroups",
    f"before 2008 ({v('Begun before 2008')}%) and since 2020 ({v('2020 or later')}%), in phase 2 ({v('Phase 2')}%) and phase 3 ({v('Phase 3')}%), and for proteins and peptides ({v('Protein or peptide')}%) and other medicines ({v('Small molecule or other')}%)",
)
# ---- side effects, leaving
q = cut(Y, 0.42, 0.6)
add("side effects, half", f"{ci(q)}; {q.nct.nunique()} trials) of the extra cases")
add("side effects, quarter", "a quarter " + ci(cut(Y, 0.22, 0.29)))
add("side effects, double", "twice the dose brought " + ci(cut(Y, 1.75, 2.5)))
add("abstract, side effects", f"two-thirds of the side effects ({plain(q).replace('%, ', '%; ')})")
rng = np.random.default_rng(3)
a, c = [cut(P, 0.42, 0.58).groupby("nct")[["a", "b"]].sum() for P in (M, X)]
k = a.index.intersection(c.index)
a, c = a.loc[k].values, c.loc[k].values
f = lambda i: a[i, 0].sum() / a[i, 1].sum() - c[i, 0].sum() / c[i, 1].sum()
r = [f(rng.integers(0, len(k), len(k))) for _ in range(4000)]
add(
    "same trials",
    f"{100 * f(np.arange(len(k))):.0f} percentage points ({100 * np.percentile(r, 2.5):.0f}–{100 * np.percentile(r, 97.5):.0f}) more of the benefit than of the side effects ({len(k)} trials",
)
a, c = [cut(P, 0.42, 0.6).groupby("nct")[["a", "b"]].sum() for P in (S, Y)]
k = a.index.intersection(c.index)
a, c = a.loc[k].values, c.loc[k].values
r = [f(rng.integers(0, len(k), len(k))) for _ in range(4000)]
add(
    "same trials, approved",
    f"for the approved dose {100 * f(np.arange(len(k))):.0f} points, −{abs(100 * np.percentile(r, 2.5)):.0f} to {100 * np.percentile(r, 97.5):.0f}, {len(k)} trials)",
)
SB = share_kept.side_by_side()
q = Q[
    Q.nct.isin(SB)
    & (Q.back != "unmatched")
    & (Q.n1 >= 10)
    & (Q.n0 >= 10)
    & (Q.e1 <= Q.n1)
    & (Q.e0 <= Q.n0)
    & (Q.what == "stopped, side effects")
]
h = cut(approved.side_effects_against_approved(q, A), 0.42, 0.6).sort_values("x").drop_duplicates("nct")
av = lambda v: 100 * np.average(v, weights=h.w)
d = (h.pt - h.pl).values
J = rng.integers(0, len(h), (4000, len(h)))
bb = [100 * np.average(d[j], weights=h.w.values[j]) for j in J]
add(
    "quit for side effects",
    f"{av(h.pl):.1f}% of participants stopped treatment because of adverse events, against {av(h.pt):.1f}% on the approved dose and {av(h.p0):.1f}% on placebo",
)
add("their difference", f"{av(d):.1f} points, {np.percentile(bb, 2.5):.1f}–{np.percentile(bb, 97.5):.1f}; {len(h)} trials")
P = side_effects.against_highest_dose(Q, "stopped, any reason")
P = P[P.x < 0.9]
ww = (1 / (1 / P.n0 + 1 / P.nl + 1 / P.nt) / P.groupby("nct").x.transform("size")).values
ix = list(P.groupby("nct").indices.values())
J = np.random.default_rng(7).integers(0, len(ix), (10000, len(ix)))


def total(v):
    v = v.values
    s = np.array([[(v[i] * ww[i]).sum(), ww[i].sum()] for i in ix])
    b = s[J].sum(1)
    b = 100 * b[:, 0] / b[:, 1]
    return 100 * np.average(v, weights=ww), *np.percentile(b, [2.5, 97.5])


t1, t2 = total(P.et / P.nt - P.e0 / P.n0), total(P.et / P.nt - P.el / P.nl)
add("leaving", f"In {len(ix):,} trials with {int(P.drop_duplicates('nct')[['nt', 'n0']].sum().sum() + P.nl.sum()):,} participants")
add("leaving, highest against placebo", f"(difference {t1[0]:.1f} percentage points, {t1[1]:.1f} to {t1[2]:.1f})".replace("-", "−"))
add("leaving, lower", f"{t2[0]:.1f} points ({t2[1]:.1f}–{t2[2]:.1f}) fewer left")
print("leaving, highest dose minus placebo: %.2f [%.2f, %.2f]" % t1)
# ---- direct comparison
d, a1, _ = r2("death", "all")
add("deaths", f"Among {int(d.people):,} participants of {int(d.trials):,} trials, {int(d.events):,} died")
add("deaths, ratio", "was " + a1)
add("deaths, half", f"and {r2('death', 'a half')[1]} at half the dose")
d, _, b1 = r2("serious event", "all")
add(
    "serious",
    f"of which {int(d.events):,} occurred among {int(d.people):,} participants of {int(d.trials):,} trials, were slightly fewer on the lower dose {b1}",
)
d = DI.loc[("death", "5 % or more died")]
add(
    "deadly illnesses",
    f"In the {int(d.trials)} trials in which 5% or more of the participants died, the risk ratio was {d.ratio:.2f} ({d.lo:.2f}–{d.hi:.2f})",
)
d = DI.loc[("serious event", "cancer")]
add(
    "cancer, serious",
    f"serious adverse events were {100 * (1 - d.ratio):.0f}% ({100 * (1 - d.hi):.0f}–{100 * (1 - d.lo):.0f}%) fewer on lower doses",
)
da = DI.loc[("death", "all")]
add(
    "abstract, direct",
    f"Among {int(da.people):,} participants randomized to different doses, lower doses did not raise the risk of death (risk ratio {da.ratio:.2f}, {da.lo:.2f}–{da.hi:.2f})",
)
de, se = DI.loc[("death", "every trial")], DI.loc[("serious event", "every trial")]
assert abs(de.ratio - da.ratio) < 0.005 and abs(se.ratio - DI.loc[("serious event", "all")].ratio) < 0.005
TR = direct_comparison.titles_that_were_read()
mg = pd.read_csv(RESULTS / "deaths_margin.csv").set_index(["what", "value"])
dq = mg.loc[("death", "difference per 1,000 people")]
sm = lambda v, k=1: f"{v:.{k}f}".replace("-", "−")
add("non-inferiority", f"excludes an increase of 5% or more (one-sided *P* = {mg.est[('death', 'p, increase of 5 % or more')]:.3f})")
add("difference per 1,000", f"the difference was {sm(dq.est)} deaths per 1,000 people ({sm(dq.lo)} to {sm(dq.hi)})")
d = DI.loc[("death", "over a year")]
add(
    "over a year",
    f"in the {int(d.trials)} trials that lasted more than a year, with {int(d.events):,} deaths, the ratio was {d.ratio:.2f} ({d.lo:.2f}–{d.hi:.2f})",
)
PD = pd.read_csv(RESULTS / "deaths_against_placebo.csv")
z = lambda r: f"({r.lo:.2f}–{r.hi:.2f})"
add(
    "against placebo",
    f"in the {int(PD.trials[0]):,} trials that also had a placebo group, the risk of death was {PD.ratio[0]:.2f} times {z(PD.iloc[0])} that on placebo on the highest dose and {PD.ratio[1]:.2f} times {z(PD.iloc[1])} on lower doses",
)
add(
    "deaths on placebo",
    f"({int(PD.deaths_placebo[0]):,} deaths on placebo, {int(PD.deaths_placebo[2]):,} of them in trials of more than a year)",
)
d = DI.loc[("death", "cancer")]
add("cancer, deaths", f"where the ratio was {d.ratio:.2f} ({d.lo:.2f}–{d.hi:.2f}), survival was slightly shorter")
assert d.events > 0.5 * DI.loc[("death", "5 % or more died")].events
d = DI.loc[("death", "not cancer")]
add("not cancer", f"Outside cancer the ratio was {d.ratio:.2f} ({d.lo:.2f}–{d.hi:.2f})")
GI = [
    "heart and vessels",
    "lungs",
    "infections",
    "diabetes, weight, blood fats",
    "brain, nerves, mind",
    "joints, skin, gut",
    "other illnesses",
]
assert all(DI.loc[("death", g)].lo < 1 for g in GI) and len(GI) == 7
add("titles read", f"The titles of {len(TR)} trials that otherwise qualified")
add(
    "titles read",
    f"{len(share_kept.OWN)} had drawn their own participants by lot to doses given at the same time and were used, and {len(TR) - len(share_kept.OWN)}, which followed",
)
# ---- curves, amounts
uu = np.log(dose_curves.GRID)
wm = np.exp(-0.5 * ((uu - mix[0]) / np.exp(mix[1])) ** 2)
wm /= wm.sum()
sh = dose_curves.saturation(0.5, dose_curves.GRID)
add(
    "median curve",
    f"this dose was {100 * np.exp(mix[0]):.0f}% of the approved dose, and it varied between medicines by a factor of {np.exp(np.exp(mix[1])):.1f}",
)
add("over 90 %", f"a third of medicines ({p0(wm[sh > 0.9].sum())}%) and less than 60% for {p0(wm[sh < 0.6].sum())}%")
add("place of the dose", f"The typical approved dose is {1 / np.exp(mix[0]):.1f} times")
add("double, predicted", f"should add {100 * ((wm * dose_curves.saturation(2.0, dose_curves.GRID)).sum() - 1):.0f}% to the effect")
kn = AT[(AT.half_hi - AT.half_lo) < 0.25]
add(
    "known best",
    f"Among the {len(kn)} medicines known best, half the dose keeps {p0(AT.half['empagliflozin'])}% of the effect of empagliflozin and {p0(AT.half['guselkumab'])}% of that of guselkumab, but {p0(AT.half['apremilast'])}% for apremilast and {p0(AT.half['elagolix'])}% for elagolix and abrocitinib",
)
assert p0(AT.half["elagolix"]) == p0(AT.half["abrocitinib"])
sg, tz = [f"{p0(AT.half[z])}% ({p0(AT.half_lo[z])}–{p0(AT.half_hi[z])}%)" for z in ("semaglutide", "tirzepatide")]
assert sg == tz
add("semaglutide", f"Semaglutide and tirzepatide each keep {sg} of their effect")
V = pd.read_csv(RESULTS / "curves_by_field.csv")
V = V[V.field != "Other"]
add(
    "fields, place",
    f"in the {'ten' if len(V) == 10 else len(V)} fields with 30 or more trials the typical highest dose tested was {V.times.min():.0f} to {V.times.max():.0f} times that dose",
)
add(
    "80 to 93",
    f"{100 * dose_curves.saturation(0.5, 1 / 3):.0f}% at 3 times and {100 * dose_curves.saturation(0.5, 1 / 12):.0f}% at 12 times",
)
am = lambda D, n: (lambda s: f"{n * s[0]:.1f} times ({n * s[1]:.1f}–{n * s[2]:.1f})")(share_kept.share(D))
add("two people", f"achieves {am(half, 2)} the total benefit with {am(cut(Y, 0.42, 0.6), 2)} the side effects")
add("four people", f"{am(cut(S, 0.22, 0.29), 4)} the benefit with {am(cut(Y, 0.22, 0.29), 4)} the side effects")
sec = [x / (1 - x) for x in share_kept.share(half)[:3]]
add(
    "second patient",
    f"The second half of a dose brings its taker {100 - 100 * share_kept.share(half)[0]:.0f}% of the benefit; given to a second patient in equal need, it brings {p0(share_kept.share(half)[0])}%, {sec[0]:.1f} times ({sec[1]:.1f}–{sec[2]:.1f}) as much",
)
assert 4 <= sec[0] <= 5
add("abstract, second patient", "the second half of such a dose would do four to five times as much good")
SH = pd.read_csv(RESULTS / "strengths_summary.csv").set_index("what")
w1, w2 = SH.loc["waste that cancels the gain at half the dose"], SH.loc["waste that cancels the gain at a quarter"]
add(
    "waste",
    f"if {p0(w1.value)}% ({p0(w1.lo)}–{p0(w1.hi)}%) of the medicine were wasted at half the dose, or {p0(w2.value)}% ({p0(w2.lo)}–{p0(w2.hi)}%) at a quarter",
)
nv = lambda k: int(SH.loc[k].iloc[0])
add(
    "shelf",
    f"of the {nv('tablets and capsules')} medicines that were tested as tablets or capsules, {nv('half on the market')} are sold in the United States in a strength that gives half of the highest approved dose, and {nv('a quarter on the market')} in one that gives a quarter",
)
# ---- forecast
sg = lambda v: f"{v:.0f}".replace("-", "−")
a24, b24 = forecast_sets.split()
FO = pd.read_csv(RESULTS / "forecast.csv").set_index("dose")
fl = np.loadtxt(RESULTS / "forecast_single_trials.txt")
fh = FO.loc["half"]
add("forecast, trials", f"in {b24.nct.nunique()} trials begun since with {b24.drug[b24.drug != ''].nunique()} other medicines")
add(
    "forecast, half",
    f"At half the dose the earlier trials foretold {p0(fh.early)}%, and the later ones showed {p0(fh.later)}% ({p0(fh.later_lo)}–{p0(fh.later_hi)}%)",
)
add(
    "forecast, missed",
    f"({p0(FO.later['a third'])}% against {p0(FO.early['a third'])}%, and {p0(FO.later['two thirds'])}% against {p0(FO.early['two thirds'])}%)",
)
assert [d for d, r in FO.iterrows() if not r.later_lo <= r.early <= r.later_hi] == ["a third", "two thirds"]
FP = pd.read_csv(RESULTS / "forecast_place_on_curve.csv").set_index("trials")
r = FP.loc["chi-square of the six misses, p"]
add("forecast, chance", f"(chi-square, {r.times:.1f} on 6 degrees of freedom; *P* = {r.lo:.3f})")
a_, b_, c_ = [FP.loc[k] for k in ("begun before 2014", "later", "later over earlier")]
add(
    "forecast, place",
    f"was {b_.times:.1f} times the dose of half-maximal effect in the later and {a_.times:.1f} times in the earlier trials (ratio {c_.times:.1f}, {c_.lo:.1f}–{c_.hi:.1f})",
)
add("forecast, methods", f"divided into {a24.nct.nunique()} begun before 2014 and {b24.nct.nunique()} begun later")
y3 = [share_kept.share(cut(forecast_sets.split(y)[1], 0.42, 0.58))[0] for y in (2010, 2012, 2016)]
y4 = [share_kept.share(cut(forecast_sets.split(y)[0], 0.42, 0.58))[0] for y in (2010, 2012, 2016)]
assert max(abs(v - fh.later) for v in y3) < 0.01 and max(abs(v - fh.early) for v in y4) < 0.01
add("forecast, other years", "changed neither forecast nor result at half the dose by more than one percentage point")
# ---- cancer
CA = pd.read_csv(RESULTS / "cancer_responses.csv").set_index(["kind", "dose"])
r5 = lambda k, d: CA.loc[(k, d)]
cr = lambda r: f"{p0(r.ratio)}% ({p0(r.lo)}–{p0(r.hi)}%"
h5, t5, l5 = r5("alone", "half"), r5("alone", "a third or less"), r5("alone", "all lower doses")
add(
    "cancer",
    f"half the dose kept {cr(h5)}) of the responses ({int(h5.trials)} trials, {int(h5.people):,} patients), a third of the dose or less {cr(t5)}; {int(t5.trials)} trials), and all lower doses together {cr(l5)}; {int(l5.trials)} trials, {int(l5.people):,} patients",
)
VC = pd.DataFrame([json.loads(l) for l in open(READINGS / "cancer.jsonl")])
add("cancer, read", f"We read {len(VC)} candidate trials one by one and kept the {int(VC.use.sum())} in which")
add("cancer, left out", f"read the {len(VC)} trials found. The {int((~VC.use).sum())} left out were")
PC = rd("cancer_responses.pkl")
CT = pd.read_csv(RESULTS / "cancer_times.csv").set_index(["what", "kind", "dose"])
WT = rd("cancer_times.pkl")
ct = lambda w, d: CT.loc[(w, "all", d)]
cz = lambda r: f"{r.ratio:.2f} times ({r.lo:.2f}–{r.hi:.2f}; {int(r.trials)} trials"
add("cancer, times", f"in the {WT.nct.nunique()} trials that reported them by dose")
add(
    "cancer, half",
    f"On half the dose the time without progression was {cz(ct('progression', 'half'))}) and survival {cz(ct('survival', 'half'))}) that on the higher dose",
)
r, q_ = ct("progression", "all lower doses"), ct("survival", "all lower doses")
add("cancer, all lower", f"{cz(r)}, {int(r.people):,} patients) and {cz(q_)}, {int(q_.people):,} patients)")
VK = pd.DataFrame([json.loads(l) for l in open(READINGS / "cancer_time.jsonl")])
add(
    "cancer, times read",
    f"we added {len(VK)} that reported such times but no usable response; reading their descriptions left {int(VK.use.sum())}",
)
add(
    "cancer, responses",
    f"In {PC[PC.nct.isin(PC.groupby('nct')[['el', 'et']].sum().sum(axis=1).loc[lambda v: v > 0.4].index)].nct.nunique()} of the {PC.nct.nunique()} trials kept",
)
# ---- who loses
SM = pd.read_csv(RESULTS / "extra_spread.csv")
re1 = SM[SM.differ.isna()].set_index("group")
mk = SM[SM.differ.notna()].set_index(["group", "differ"]).measure
a1 = re1.loc["all lower doses"]
add(
    "spread",
    f"In {int(a1.trials)} trials that reported means with standard deviations, the extra spread on lower doses was {sg(100 * a1.measure)}% ({sg(100 * a1.lo)} to {sg(100 * a1.hi)}%) of this amount",
)
Zm = lambda w, c=0.0: 100 * mk[("all lower doses: " + w, c)]
add(
    "spread, simulated",
    f"the method returned {sg(Zm('a few lose everything'))}% when a few lost everything and {sg(abs(round(Zm('everyone loses a little'))))}% when everyone lost a little",
)
a1 = re1.loc["main outcome felt"]
LO = pd.read_csv(RESULTS / "patients_who_lose_everything.csv").set_index("what")
add(
    "lose everything",
    f"at most {LO.value['differ by 0.25']:.0f} of 100 can lose the whole benefit on half the dose ({LO.value['differ by 0.0'] if 'differ by 0.0' in LO.index else LO.value['differ by 0']:.0f} if all respond alike to the full dose, {LO.value['differ by 0.5']:.0f} if their responses differ by half), against {100 * (1 - share_kept.share(half)[0]):.0f} if a few bore the whole loss",
)
add("spread, symptoms", f"({sg(100 * a1.measure)}%, {sg(100 * a1.lo)} to {sg(100 * a1.hi)}%)")
SL = pd.read_csv(RESULTS / "spread_between_patients.csv").set_index("effect").loc["above 1"]
add(
    "spread, strong medicines",
    f"would have widened the spread at half the dose by {100 * (SL.few_lose_all - 1):.0f}%; it changed by {sg(100 * (SL.ratio - 1))}% ({sg(100 * (SL.lo - 1))} to {sg(100 * (SL.hi - 1))}%; {int(SL.trials)} trials",
)
GO = pd.read_csv(RESULTS / "easy_and_hard_goals.csv").set_index("group")
g1, g2 = GO.loc["half the dose"], GO.loc["a third or less"]
add(
    "goals",
    f"In {int(g1.trials)} trials it kept {p0(g1.easy)}% ({p0(g1.easy_lo)}–{p0(g1.easy_hi)}%) of the extra patients who reached the easiest goal and {p0(g1.hard)}% ({p0(g1.hard_lo)}–{p0(g1.hard_hi)}%) of those who reached the hardest",
)
add("goals, difference", f"(difference {p0(g1['diff'])} points, {p0(g1.diff_lo)}–{p0(g1.diff_hi)}")
add("goals, legend", f"(half the dose, {int(g1.trials)} trials; a third or less, {int(g2.trials)} trials)")
add("goals, shifted", f"the hardest goal would keep {p0(g1.shifted)}% at half the dose")
# ---- people who are already well
WL = pd.read_csv(RESULTS / "already_well.csv").set_index("group")
WT = pd.read_csv(RESULTS / "already_well_trials.csv").set_index("medicine")
w1, w2, w3 = (WL.loc[k] for k in ("all trials", "full dose is the highest on the label", "40 weeks or longer"))
cw = lambda r: f"{p0(r.share)}% ({p0(r.lo)}–{p0(r.hi)}%)"
kept = lambda m: p0(WT.eh[m] / WT.ef[m])
WS = WL[WL.people.notna()].share  # all trials and every group of them
add(
    "abstract, already well", f"In {int(w1.trials)} trials of people already well on a medicine, half the dose kept {cw(w1)} of the benefit"
)
add("already well, trials", f"The register holds {int(w1.trials)} trials that asked this")
add("already well, medicines", f"one of {int(w1.medicines)} medicines")
add("already well, people", f"({int(w1.people):,} participants, followed for a median of {w1.weeks:.0f} weeks)")
add("already well, share", f"halving the dose kept {cw(w1)} of the benefit")
add("already well, label", f"{cw(w2)} in the {int(w2.trials)} trials whose full dose was the highest on the label")
add(
    "already well, of 100",
    f"Of 100 people who were well, {w1.full:.0f} stayed well on the full dose, {w1.half:.0f} on half of it and {w1.without:.0f} on placebo ({int(w1.counted)} trials",
)
add("already well, groups of trials", f"between {p0(WS.min())}% and {p0(WS.max())}% in every group of trials")
add(
    "already well, long trials",
    f"{int(w3.trials)} trials that followed people for 40 weeks or longer ({p0(w3.share)}%, {p0(w3.lo)}–{p0(w3.hi)}%)",
)
add("already well, bimekizumab", f"bimekizumab ({kept('bimekizumab')}%) and dexlansoprazole ({kept('dexlansoprazole')}%)")
add("already well, baricitinib", f"baricitinib in eczema ({kept('baricitinib')}%)")
add("already well, search", f"({WL.trials['found by the search of words']:.0f} trials)")
add("already well, near-misses", f"the {WL.trials['near-misses, left out with a reason']:.0f} near-misses")
HALVED = {  # words of the US label that halve the dose, or allow it, after the first 16 weeks
    "bimekizumab": r"Weeks 0, 4, 8, 12, and 16, then every 8 weeks thereafter",
    "lebrikizumab": r"every 2 weeks until Week 16 or later, when adequate clinical response is achieved\. The maintenance dose of EBGLYSS is 250 mg every 4 weeks",
    "nemolizumab": r"After 16 weeks of treatment, for patients who achieve clear or almost clear skin, a dosage of 30 mg every 8 weeks is recommended",
    "tralokinumab": r"300 mg every 4 weeks may be considered for adult patients below 100 kg who achieve clear or almost clear skin after 16 weeks",
}
label = lambda m: " ".join(json.dumps(json.load(gzip.open(LABELS / f"{m}.json.gz", "rt"))).split())
found = [m for m, words in HALVED.items() if re.search(words, label(m))]
add(
    "labels that halve the dose",
    f"For {({4: 'four'}).get(len(found), len(found))} antibodies against skin disease the US label already halves the dose, or allows it, after the first 16 weeks ({', '.join(found[:-1])} and {found[-1]})",
)

# ---- tests passed
WP = pd.read_csv(RESULTS / "tests_passed.csv")
w6 = WP.drop_duplicates("what").set_index("what")
wa, wb, wc, wd = [
    w6.loc[k]
    for k in (
        "half passes where the approved dose passes",
        "the same in phase 3",
        "approved dose passes",
        "approved dose better than half of it",
    )
]
tt = rd("tests_passed.pkl")
nm = tt.groupby("drug").zd.agg(lambda v: (v > 1.96).any())
hs = share_kept.share(half)
add(
    "passed",
    f"the approved dose beat placebo (two-sided *P* < 0.05) in {int(wc.n)} of the {len(tt)} that tested both, and half of it did so in {int(wa.n)} of these ({p0(wa['share'])}%, {p0(wa.lo)}–{p0(wa.hi)}%) and in {int(wb.n)} of the {int(wb.of)} in phase 3 ({p0(wb['share'])}%)",
)
add(
    "told apart",
    f"Only {int(wd.n)} of the {len(tt)} ({p0(wd['share'])}%, {p0(wd.lo)}–{p0(wd.hi)}%) showed the approved dose to be better than half of it, and for {int((~nm).sum())} of {len(nm)} medicines no trial did",
)
add(
    "participants needed",
    f"takes about {1 / (1 - hs[0]) ** 2:.0f} times ({1 / (1 - hs[1]) ** 2:.0f}–{1 / (1 - hs[2]) ** 2:.0f}) as many participants",
)
# ---- half the dose as a new medicine, patients who reach a goal, trials still running, prices
NT = pd.read_csv(RESULTS / "half_as_a_new_medicine_standards.csv").set_index("what").medicines
NM = pd.read_csv(RESULTS / "half_as_a_new_medicine.csv").set_index("drug")
n_ = lambda k: int(NT[k])
WORD = {2: "two"}
ok, no = n_("keeps more than 50 %"), n_("keeps less than 50 %")
wk = n_("approved dose beats placebo")
assert no == 0 and NM.loc[["semaglutide", "secukinumab", "dapagliflozin", "rosuvastatin"]].passes.all()
add("abstract, new medicine", f"half the approved dose is shown to do so for {ok} of {wk} medicines and to fall short for none")
add("new medicine", f"For {wk} medicines the approved dose beat placebo. For {ok}, including semaglutide")
add(
    "new medicine, others",
    f"had half the dose kept {p0(share_kept.share(half)[0])}% of the effect of every medicine, {NT['expected to pass if every half dose kept 82 %']:.0f} would have been expected to pass in trials of this size, and had it kept exactly half, {WORD[round(NT['expected to pass if every half dose kept 50 %'])]}. For the other {wk - ok} the trials cannot tell, and for a few, such as febuxostat ({p0(NM.share['febuxostat'])}%, {p0(NM.lo['febuxostat'])}–{p0(NM.hi['febuxostat'])}%)",
)
add("new medicine, against placebo", f"Half the dose also beat placebo, for {n_('half beats placebo')} of the {wk} medicines")
add(
    "new medicine, stricter",
    f"With two-thirds of the effect as the standard, {n_('keeps more than 67 %')} passed and {WORD[n_('keeps less than 67 %')]} were shown to keep less",
)
add("new medicine, fixed margin", f"a stricter rule that {int(NT[[k for k in NT.index if k.startswith('fixed margin')][0]])} medicines met")
add("new medicine, labels", f"for {ok} medicines the trials already show that it is more than half of the effect")
assert len(NM) == len(nm) == n_("medicines with both doses")
DR = pd.read_csv(READINGS / "direction.csv")
add("directions read", f"The main outcomes of the other {B.nct.nunique() - S.nct.nunique()} were read as well")
add("directions read", f"{(DR.better == 0).sum()} more trials were left out on this reading")
assert len(DR) == (DR.better == 0).sum() + B.nct.nunique() - S.nct.nunique()
HD = pd.read_csv(RESULTS / "of_100_patients.csv").set_index("group")
g0 = HD.loc["goal, all trials"]
GP = rd("goals_reached.pkl")
r0 = lambda v: f"{v:.0f}"
add("100 patients", f"In the {int(g0.trials)} trials whose main outcome was the number of people who reached a goal")
add(
    "100 patients",
    f"{r0(g0.placebo)} of 100 patients reached it on placebo, {r0(g0.half)} on half the approved dose and {r0(g0.full)} on the approved dose",
)
add(
    "one more patient",
    f"{g0.need_first:.1f} ({g0.need_first_lo:.1f}–{g0.need_first_hi:.1f}) have to take half the dose, but {r0(g0.need_second)} ({r0(g0.need_second_lo)}–{r0(g0.need_second_hi)}) have to go from half to the full dose",
)
g3 = HD.loc["side effects, all trials"]
add(
    "side effects, cases",
    f"the first half of the dose added {r0(g3['first'])} cases ({r0(g3.first_lo)}–{r0(g3.first_hi)}) per 100 people and the second half {r0(g3.second)} ({r0(g3.second_lo)}–{r0(g3.second_hi)})",
)
add(
    "100 patients, methods",
    f"The {len(GP)} trials ({GP.drug.nunique()} medicines, {int((GP.n0 + GP.nh + GP.nf).sum()):,} participants in the three groups; Supplementary Table 19)",
)
q_ = HD.loc["side effects, the trials with a goal"]
add(
    "side effects, same trials",
    f"In the {int(q_.trials)} of these trials that also had a goal, the second half of the dose added {q_.second:.1f} cases ({sm(q_.second_lo)} to {q_.second_hi:.1f})",
)
add("figure 1b", f"averages of {len(GP)} trials")
assert int(g3.trials) == cut(Y, 0.42, 0.6).nct.nunique()
RS = pd.read_csv(RESULTS / "trials_still_running_summary.csv").set_index("what").value
add(
    "running",
    f"{RS['kept']:.0f} placebo-controlled trials that test half of their highest dose were running or about to start, with {RS['people planned']:,.0f} planned participants",
)
add("running, foretold", f"half of it should keep {p0(RS['foretold'])}% of its effect on average")
assert RS["half report, lo"] > 0.75
add("running, methods", f"all {RS['running placebo trials']:,.0f} randomized trials of phase 2 or 3")
add(
    "running, methods",
    f"In {RS['half of the highest dose']:.0f} of them one dose was 0.42 to 0.58 of the highest. We read these and left out {RS['half of the highest dose'] - RS['kept']:.0f} that",
)
add(
    "running, methods",
    f"clearly worked in {p0(RS['clear so far'])}% of such trials so far, which would be about {RS['expected clear']:.0f} of the {RS['kept']:.0f}",
)
add(
    "running, methods",
    f"In samples of {RS['expected clear']:.0f} past trials the average share at half the dose lay between {p0(RS['range_lo'])} and {p0(RS['range_hi'])}%, and in samples of {RS['expected clear'] // 2:.0f} between {p0(RS['half report, lo'])} and {p0(RS['half report, hi'])}%",
)
PZ = pd.read_csv(RESULTS / "prices.csv").iloc[0]
add(
    "price",
    f"half the strength cost {p0(PZ.ratio)}% ({p0(PZ.lo)}–{p0(PZ.hi)}%; {int(PZ.medicines)} medicines) as much as one of the full strength",
)
add("price, methods", f"({int(PZ.pairs)} pairs of {int(PZ.medicines)} medicines)")
# ---- doses people take
RU = pd.read_csv(RESULTS / "doses_people_take.csv").set_index("group")
RM = pd.read_csv(RESULTS / "doses_people_take_by_medicine.csv")
D25 = survey_doses.load()
U25 = survey_doses.doses(D25)
tot = survey_doses.number(U25.id, survey_doses.design(D25))
hi1, lo1 = RU.loc["highest dose or more"], RU.loc["half or less"]
add("people", f"{tot[0]:.0f} million people ({tot[1]:.0f}–{tot[2]:.0f} million) took one of {U25.m.nunique()} common medicines")
add(
    "people, highest",
    f"An estimated {hi1.millions:.1f} million ({hi1.m_lo:.1f}–{hi1.m_hi:.1f} million) took the highest approved dose of one of them, and {lo1.millions:.1f} million ({lo1.m_lo:.1f}–{lo1.m_hi:.1f} million) half of it or less",
)
FU = pd.read_csv(RESULTS / "doses_people_take.csv").set_index("group")
add(
    "people, unknown filled",
    f"could not be computed ({100 * U25.x.isna().mean():.0f}% of the pairs of person and medicine) were spread like the known ones, the numbers would be {FU.millions['highest dose, unknown filled in']:.1f} and {FU.millions['half or less, unknown filled in']:.1f} million",
)
add(
    "abstract, people",
    f"an estimated {hi1.millions:.1f} million people in the United States took the highest approved dose of one of {U25.m.nunique()} common medicines",
)
add("survey", f"({len(D25):,} purchases by {D25.DUPERSID.nunique():,} people) we took {len(survey_doses.TOP)} medicines")
add("survey, unknown", f"unknown for {100 * U25.x.isna().mean():.0f}% of the {len(U25):,} pairs")
SP = pd.read_csv(RESULTS / "steepness_of_curves.csv")
add("steepness", f"gave a share of {p0(SP.half.min())} to {p0(SP.half.max())}% at half the dose")
assert SP.steepness[SP.loglik.idxmax()] == 1
mm = pd.read_csv(RESULTS / "simulated_trials.csv")
dm = 100 * (mm.true - mm.returned)
assert len(dm) == 3 and min(dm) > 0
add("simulated trials", f"fell short of the true share at half the dose by {min(dm):.1f} to {max(dm):.1f} percentage points")
add("figure 1", f"All {len(cut(S, 0.03, 6))} comparisons of another dose")
add(
    "figure 1a",
    f"Shares of the benefit ({half.nct.nunique()} trials of {D.reindex(half.nct.unique()).nunique()} medicines) and of the side effects ({cut(Y, 0.42, 0.6).nct.nunique()} trials)",
)
# ---- methods
PA = rd("comparisons.pkl")
V0 = trial_readings.verdicts()
sel = PA[PA.zt.abs() > 3.3].nct.unique()
v = V0.reindex(sel)
add("pairs", f"{PA.nct.nunique():,} trials with {people(PA.nct):,} enrolled participants")
add("read", f"all {len(sel):,} trials")
add(
    "removed",
    f"loading doses ({(v.dose_ok != True).sum()} trials), dose groups that differed in more than the dose ({(v.fair != True).sum()})",
)
add("removed", f"were doubtful ({((v.benefit != True) | v.index.isin(trial_readings.TROUBLE)).sum()})")
add("removed", f"antibody responses to vaccines ({v.kind.isin(['challenge', 'antibody']).sum()})")
add("left", f"{M.nct.nunique()} trials with {len(M):,} comparisons")
add("both sets", f"{len(T):,} trials")
add("approved, tested", f"were tested in {B.nct.nunique()} trials, and the approved dose clearly worked in {S.nct.nunique()}")
add("labels", f"left {len(label_doses.DOSES)} medicines")
add("label numbers", "apart from 11 that follow")
add("wrong matches", f"removed {len(label_doses.WRONG_MATCHES)} trials")
c0 = rd("medicines.pkl")
c0 = c0[c0.drug != ""].drug.value_counts()
add("two or more dose trials", f"two or more dose trials ({(c0 >= 2).sum()})")
add("weeks", f"after a median of {np.loadtxt(RESULTS / 'weeks_to_main_outcome.txt')[1]:.0f} weeks")
add("software", f"Python {platform.python_version()} with numpy {np.__version__}, pandas {pd.__version__} and scipy {scipy.__version__}")
# ---------- Extended Data tables
STEP = [
    ("A twentieth", 0.02, 0.075),
    ("A tenth", 0.075, 0.15),
    ("A sixth", 0.15, 0.22),
    ("A quarter", 0.22, 0.29),
    ("A third", 0.29, 0.42),
    ("Half", 0.42, 0.6),
    ("Two thirds", 0.6, 0.8),
    ("One and a half", 1.25, 1.75),
    ("Double", 1.75, 2.5),
    ("Three to five times", 2.5, 6),
]
STM = {"Half": (0.42, 0.58), "Two thirds": (0.58, 0.72)}


def cell(P, lo, hi):
    d = cut(P, lo, hi)
    s = share_kept.share(d) if d.nct.nunique() >= 12 else None
    return "–" if s is None else f"{p0(s[0])}% ({p0(s[1])}–{p0(s[2])}); {s[3]:,}" if s[1] > -0.5 and s[2] < 3 else f"uncertain; {s[3]:,}"


ED = {}
tb = "**Extended Data Table @ | Share of the full effect by dose.** Percentage of the effect at the reference dose, with 95% confidence interval and number of trials. Side effects, 20 common side effects by name. A dash marks fewer than 12 trials; “uncertain”, a confidence interval wider than the scale of the figure.\n\n| Dose | Benefit, approved dose = 100% | Side effects, approved dose = 100% | Benefit, highest dose = 100% | Benefit that patients feel | Benefit that is measured | Side effects, highest dose = 100% |\n|---|---|---|---|---|---|---|\n"
for n, lo, hi in STEP:
    a, b = STM.get(n, (lo, hi))
    tb += (
        f"| {n} | {cell(S, lo, hi)} | {cell(Y, lo, hi)} | "
        + (" | ".join(cell(P, a, b) for P in (M, F, K, X)) if hi < 1 else "– | – | – | –")
        + " |\n"
    )
ED["dose"] = tb
tb = (
    "**Extended Data Table @ | The rule in different kinds of trials and medicines.** Share of the benefit kept at half of the highest dose tested.\n\n| Trials | Share kept (95% confidence interval) | Number of trials |\n|---|---|---|\n"
    + "".join(f"| {k} | {p0(r.half)}% ({p0(r.lo)}–{p0(r.hi)}%) | {int(r.trials)} |\n" for k, r in G.iterrows())
)
e = rd("effects.pkl")
e = e[(e.route == "groups") & (e.scale == "risk difference")].groupby("nct").agg(top=("v1", "max"), pl=("v0", "first"))
hh = cut(M, 0.42, 0.58)
low = hh[(hh.scale == "risk difference") & (hh.nct.map(e.top) < 0.6)]
wide = hh[hh.nct.isin(M[M.x <= 0.13].nct)]
UG = pd.read_csv(RESULTS / "unreported_dose_groups.csv").set_index("trials")
whole, missing = UG.loc["every registered dose group reported"], UG.loc["some missing"]
j = pd.read_csv(RESULTS / "second_program.csv").iloc[0]
full = f"{p0(whole.share)}% ({p0(whole.lo)}–{p0(whole.hi)}%"
nc = half.assign(a=np.sign(half.et) * half.e / half.m, b=half.et.abs() / half.m)
rt = (half.e / half.et).groupby(half.nct).mean().values
rb = np.median(rt[np.random.default_rng(9).integers(0, len(rt), (4000, len(rt)))], axis=1)
ci9 = f"{p0(np.median(rt))}% ({p0(np.percentile(rb, 2.5))}–{p0(np.percentile(rb, 97.5))}%)"
add(
    "no limit",
    f"without any limit on the weight of single trials ({p0(share_kept.share(nc)[0])}%) and for the median of the single trials ({p0(np.median(rt))}%;",
)
add("ceiling", ci(low) + ") when no group exceeded 60%")
add("wide range", ci(wide) + ") in trials with a wide range of doses")
add(
    "all groups reported",
    f"{full}) in trials that reported every dose group they had registered ({int(whole.registered)} of {int(whole.registered + missing.registered)}",
)
add("programs agree", f"within 0.02 in {100 * j['within_0.02']:.0f}% of {int(j.comparisons)} shared comparisons")
rowc = lambda n, D: f"| {n} | {ci(D)}) | {D.nct.nunique()} |\n"
af = cut(U[(U.nct.map(T.start) > U.nct.map(A.drug).map(fa)).values], 0.42, 0.6)
ED["kinds"] = tb
tb = (
    "**Extended Data Table @ | Checks of the main result.** Share of the benefit kept at half the dose.\n\n| Check | Share kept (95% confidence interval) | Number of trials |\n|---|---|---|\n"
    + rowc("Approved dose, main result", half)
    + rowc("Approved dose at least 5 standard errors from placebo", half[half.zt.abs() > 5])
    + rowc("All trials, whether or not the medicine worked", u)
    + rowc("One trial for each medicine", W)
    + f"| Conventional random-effects meta-analysis of the trials | {cst(STDM.iloc[0])} | {int(STDM.n[0])} |\n| The same with one estimate for each medicine | {cst(STDM.iloc[1])} | {int(STDM.n[1])} |\n"
    + rowc("No limit on the weight of a trial", nc)
    + f"| Median of the single trials | {ci9} | {len(rt)} |\n"
    + "".join(f"| {k} | {mr(r) if r.lo == r.lo else p0(r.share) + '%'} | {int(r.trials)} |\n" for k, r in MA.iterrows())
    + rowc("Label recommends one dose only", half[half.nct.isin(one)])
    + rowc("Label recommends a range of doses", half[~half.nct.isin(one)])
    + rowc("Trial began before the medicine was approved", cut(S[(S.nct.map(T.start) <= S.nct.map(A.drug).map(fa))], 0.42, 0.6))
    + rowc("Trial began after approval", cut(S[late], 0.42, 0.6))
    + rowc("Trial began after approval, whether or not the medicine worked", af)
    + rowc("Highest dose tested, main result", hh)
    + rowc("Outcome a share of people, no group above 60%", low)
    + rowc("Lowest dose an eighth of the highest or less", wide)
    + f"| Every registered dose group reported | {full}) | {int(whole.with_half)} |\n"
    + rowc("Second program, differences reported by sponsors", cut(R[np.abs(R.vt / R.st) > 3.3], 0.42, 0.58))
)
rr5 = lambda n, r, e="responses": f"| {n} | {r.ratio:.2f} ({r.lo:.2f}–{r.hi:.2f}) | {int(r.trials)} | {int(r[e]):,} | {int(r.people):,} |\n"
ED["checks"] = tb
tb = (
    "**Extended Data Table @ | Cancer: lower against higher doses of the same medicine.** Ratio of the number of patients with an event, or of two median times, with 95% confidence interval. Responses, trials read one by one; deaths and serious adverse events, all cancer trials of Fig. 4.\n\n| Event and dose | Ratio | Trials | Events | Patients |\n|---|---|---|---|---|\n"
    + "".join(
        rr5(n, r5(k, d))
        for n, k, d in (
            ("Response, medicine alone, a third or less", "alone", "a third or less"),
            ("Response, medicine alone, half", "alone", "half"),
            ("Response, medicine alone, 0.6 to 0.9", "alone", "0.6 to 0.9"),
            ("Response, medicine alone, all lower doses", "alone", "all lower doses"),
            ("Response, added to other treatment, half", "add-on", "half"),
            ("Response, added to other treatment, all lower doses", "add-on", "all lower doses"),
        )
    )
    + "".join(
        f"| {n} | {r.ratio:.2f} ({r.lo:.2f}–{r.hi:.2f}) | {int(r.trials)} | – | {int(r.people):,} |\n"
        for n, r in (
            ("Median time without progression, half", ct("progression", "half")),
            ("Median time without progression, all lower doses", ct("progression", "all lower doses")),
            ("Median survival, half", ct("survival", "half")),
            ("Median survival, all lower doses", ct("survival", "all lower doses")),
        )
    )
    + rr5("Death, all lower doses", DI.loc[("death", "cancer")], "events")
    + rr5("Serious adverse event, all lower doses", DI.loc[("serious event", "cancer")], "events")
)
pc = lambda v: f"{sg(100 * v)}%"
one6 = lambda v, a, b: f"{p0(v)}%" if v in (0, 1) else f"{p0(v)}% ({p0(max(0, a))}–{p0(min(1, b))}%)"
NS = {
    "all lower doses": "All lower doses, main result",
    "half the dose": "Half the dose",
    "primary outcomes only": "Primary outcomes only",
    "main outcome felt": "Trials whose main outcome is felt",
    "main outcome measured": "Trials whose main outcome is measured",
    "groups of 50 or more": "All groups of 50 or more",
    "all trials, read or not": "All trials, read individually or not",
    "spreads within a factor of two": "Standard deviations within a factor of two",
}
NW = {
    "a few lose everything": "a few lose everything",
    "one in three loses half": "one in three loses half",
    "everyone loses a little": "everyone loses a little",
    "everyone loses a little, scale with a floor": "everyone loses a little, scale with a floor",
}
ED["cancer"] = tb
tb = (
    "**Extended Data Table @ | Does the loss at lower doses fall on a few patients?** Extra spread between patients on lower doses, as a percentage of the spread expected if a few lost the whole benefit and the others none. Simulated patients: sizes, means and spreads of the 281 real trials, mean of 40 runs.\n\n| Trials | Extra spread (95% confidence interval) | Number of trials |\n|---|---|---|\n".replace(
        "281", str(int(re1.loc["all lower doses"].trials))
    )
    + "".join(f"| {NS[k]} | {pc(r.measure)} ({sg(100 * r.lo)} to {sg(100 * r.hi)}%) | {int(r.trials)} |\n" for k, r in re1.iterrows())
    + "".join(
        f"| Simulated patients: {NW[k.split(': ')[1]]}{'; response to the full dose differs by half' if d else ''} | {pc(v) if round(100 * v) else '0%'} | |\n"
        for (k, d), v in mk.items()
        if k.startswith("all lower doses")
    )
)
tb += "".join(
    f"| At most so many of 100 patients lose everything on half the dose, if {n} | {LO.value[k]:.0f} | {int(re1.loc['all lower doses'].trials)} |\n"
    for n, k in (
        ("all respond alike to the full dose", [x for x in LO.index if x in ("differ by 0", "differ by 0.0")][0]),
        ("responses differ by a quarter", "differ by 0.25"),
        ("responses differ by half", "differ by 0.5"),
    )
)
ED["spread"] = tb
tb = (
    "**Extended Data Table @ | Doses people take.** People in the United States who took a medicine in 2024, and shares of those with a known dose who took the highest approved dose or half of it or less, with 95% confidence intervals.\n\n| Medicine | People, millions | Highest approved dose | Half of it or less | People in the sample |\n|---|---|---|---|---|\n"
    + "".join(
        f"| {r.medicine.capitalize()} | {r.millions:.1f} | {one6(r.top, r.top_lo, r.top_hi)} | {one6(r.half, r.half_lo, r.half_hi)} | {int(r['sample']):,} |\n"
        for _, r in RM.iterrows()
    )
)
rr7 = lambda n, g: (
    lambda r: f"| {n} | {r.ratio:.2f} ({r.lo:.2f}–{r.hi:.2f}) | {int(r.trials):,} | {int(r.events):,} | {int(r.people):,} |\n"
)(DI.loc[("death", g)])
ED["people"] = tb
tb = (
    "**Extended Data Table @ | Deaths.** Risk of death on lower doses relative to the higher dose of the same trial, and on each dose relative to placebo, with 95% confidence interval. Each trial counts for one illness.\n\n| Comparison | Risk ratio | Trials | Deaths | People |\n|---|---|---|---|---|\n"
    + "".join(
        rr7(n, g)
        for n, g in [
            ("All lower doses", "all"),
            ("Half the dose", "a half"),
            ("Trials up to half a year", "up to half a year"),
            ("Half a year to a year", "half a year to a year"),
            ("Over a year", "over a year"),
            ("Over two years", "over two years"),
            ("Cancer", "cancer"),
        ]
        + [(g[0].upper() + g[1:], g) for g in GI]
        + [("5% or more died", "5 % or more died"), ("No rule on phase or design", "every trial")]
    )
    + "".join(
        f"| Against placebo, {r.trials_of}: {r.dose} | {r.ratio:.2f} ({r.lo:.2f}–{r.hi:.2f}) | {int(r.trials):,} | {int(r.deaths):,} (placebo {int(r.deaths_placebo):,}) | |\n"
        for _, r in PD.iterrows()
    )
)
ED["deaths"] = tb
TABLES = "\n\n".join(
    ED[k].strip().replace("Table @", f"Table {i}")
    for i, k in enumerate(("checks", "dose", "kinds", "cancer", "deaths", "spread", "people"), 1)
)


def closed(s):
    """a piece of a sentence with its brackets closed"""
    n = s.count("(") - s.count(")")
    if n == 0:
        return s
    return s.rstrip(")") if n < 0 else s[1:] if s.startswith("(") else s + ")"


if __name__ == "__main__":
    (RESULTS / "extended_data_tables.md").write_text("# Extended Data Tables\n\n" + TABLES + "\n")
    F = [f"| {i} | {n} | {closed(s).replace('|', '/')} |" for i, (n, s) in enumerate(((n, s) for n, s in L if n != "software"), 1)]
    (DOCS / "FINDINGS.md").write_text(FINDINGS + "\n".join(F) + "\n")
    print(len(L), "reported statements recomputed")
