"""Names of medicines without salts and forms, and the date of their first approval in the United States (Drugs@FDA)."""

import csv
import io
import re
import zipfile

from paths import FDA_PRODUCTS

SALT = r"\b(hydrochloride|hcl|hydrobromide|sodium|disodium|potassium|calcium|magnesium|succinate|tartrate|bitartrate|fumarate|hemifumarate|maleate|mesylate|dimesylate|besylate|tosylate|ditosylate|acetate|phosphate|diphosphate|sulfate|citrate|bromide|chloride|nitrate|lactate|malate|benzoate|esylate|edisylate|xinafoate|propionate|furoate|dipropionate|valerate|butyrate|decanoate|palmitate|pamoate|trihydrate|dihydrate|monohydrate|hemihydrate|hydrate|anhydrous|medoxomil|cilexetil|etexilate|disoproxil|alafenamide|marboxil|mofetil|proxetil|axetil|pivoxil|erbumine|arginine|lysine|tromethamine|meglumine|olamine|extended[- ]release|recombinant|human|kit|camsylate|napsylate|hyclate|gluconate|stearate|oxalate|saccharate|aspartate|lauroxil|enacarbil|dimeglumine|isethionate|trometamol|sesquihydrate|hydrogen|dolomine|tebutate)\b"


def base(s):
    """name without salt, form and the four-letter suffix of biological products"""
    s = re.sub(r"\(.*?\)", " ", s.lower())
    s = re.sub(SALT, " ", s)
    s = (
        re.sub(r"-[a-z]{4}\b(?=$|\s)", "", s)
        if re.search(r"(mab|cept|ase|tide|stim|kin|insulin|toxin\w*|limus|ept|ermin|poetin)\b-[a-z]{4}\b", s)
        else s
    )
    return re.sub(r"[^a-z0-9\-]+", " ", s).strip()


def first_approval():
    """medicine -> day of its first original approval"""
    z = zipfile.ZipFile(FDA_PRODUCTS)
    rd = lambda n: csv.DictReader(io.TextIOWrapper(z.open(n), encoding="latin-1"), delimiter="\t", quoting=csv.QUOTE_NONE)
    S = {}
    for r in rd("Submissions.txt"):
        if r["SubmissionType"] == "ORIG" and r["SubmissionStatus"] == "AP":
            d = r["SubmissionStatusDate"][:10]
            S[r["ApplNo"]] = min(S.get(r["ApplNo"], "9999"), d)
    F = {}
    for p in rd("Products.txt"):
        a = p["ActiveIngredient"] or ""
        b = base(a) if a and ";" not in a else ""
        if len(b) >= 4 and p["ApplNo"] in S and S[p["ApplNo"]] > "1900":
            F[b] = min(F.get(b, "9999"), S[p["ApplNo"]])
    return F
