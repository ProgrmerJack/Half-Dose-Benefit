"""Does every dose in lib/label_doses.py stand in the text of a label? Looks for the amount per time or per day, in mg or mcg. The numbers that
do not stand there follow from the label by converting salts, concentrations or numbers of inhalations.

Reads   lib/label_doses.py; data/raw/labels/
Writes  nothing; prints the numbers that were not found
Paper   Methods, Approved doses
"""

import gzip
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from paths import LABELS
from label_doses import DOSES

if __name__ == "__main__":
    X = {
        "semaglutide": ["dailymed_rybelsus.xml"],
        "risperidone": ["dailymed_perseris.xml"],
        "fluticasone": ["brand_arnuity_ellipta.json.gz"],
    }
    n = 0
    bad = []
    for m, E in DOSES.items():
        t = ""
        for f in [re.sub(r"[^a-z0-9]", "_", m) + ".json.gz"] + X.get(m, []):
            if not (LABELS / f).exists():
                continue
            t += " " + (
                (LABELS / f).read_text()
                if f.endswith("xml")
                else " ".join(
                    " ".join(r.get(k) or [])
                    for r in json.load(gzip.open(LABELS / f, "rt"))
                    for k in ("dosage_and_administration", "dosage_and_administration_table", "dosage_forms_and_strengths")
                )
            )
        t = re.sub(r"<[^>]+>", " ", t).replace(",", "")
        for rx, a, f_, u in E:
            for v, w in ((a, "highest"), (u, "lowest")):
                if v is None:
                    continue
                n += 1
                C = set([v, v * 1000, v / 1000, v * max(f_, 1), v * max(f_, 1) / 1000, v / 2, v * max(f_, 1) * 1000])
                s = ["%.6g" % c for c in C]
                if not any(re.search(r"(?<![\d.])" + re.escape(x) + r"(?:\.0)?(?![\d.]*\d)", t) for x in s):
                    bad.append((m, rx[:30], w, v))
    print(len(DOSES), "medicines,", n, "numbers;", len(bad), "do not stand in the label in this form:")
    [print("  ", *b) for b in bad]
