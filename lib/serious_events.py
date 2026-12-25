"""Outcomes that count serious events: deaths, infarctions, strokes, clots, fractures, hospital stays, relapses, attacks of lung
disease, infections, progression. LEFT_OUT: kind -> trials whose outcome turned out to be something else when it was read.
"""

import re


KIND = [
    (
        "heart, stroke",
        r"myocardial infarct|\bstroke|major adverse c|\bmace\b|cardiovascular (?:event|death|outcome)|heart failure (?:event|hosp)|ischemic event|ischaemic event",
    ),
    ("death", r"\bdeaths?\b|mortality|\bdied\b|fatal|overall survival"),
    ("clots", r"thromboembol|\bvte\b|\bdvt\b|embolism|thrombosis"),
    ("fractures", r"fractures?\b(?!.*(?:heal|union|bmd))"),
    ("hospital", r"hospitali[sz]|emergency (?:room|department)|intensive care|mechanical ventilation"),
    ("lung attacks", r"exacerbation"),
    ("relapse", r"relaps|recurren|\bflares?\b"),
    (
        "infections",
        r"(?:incidence|occurrence|rate|number|percentage|proportion|participants with|subjects with|first).{0,60}(?:infection|influenza|illness|malaria|covid-19|zoster|tuberculosis|pneumonia|sepsis|cytomegalovirus|\bcmv\b)",
    ),
    ("progression", r"progression[- ]free|disease progression|time to progression|progression of"),
]

BAD = re.compile(
    r"free of|freedom|without|no (?:relapse|recurr|exacerb|death)|prevented|surviving|survival rate|alive|avoid|absence|not (?:having|requiring|experienc)|score|scale|questionnaire|index|severity|time to (?:sustained )?(?:improve|recover|alleviat|resol|discharge)|titer|titre|antibod|serocon|serolog|geometric|response to|\bkinetic|viral load|viral shedding|change from baseline in (?!the (?:number|frequency|rate))|duration|days? (?:in|of) hosp|clearance|eradicat|cure|hemagg|haemagg|neutrali|cell",
    re.I,
)

# read one by one, taken out by content alone: safety counts, outcomes that run the other way, relapses possible only after a response, measurements
LEFT_OUT = {
    "clots": "NCT00852397",
    "death": "NCT00514683 NCT00804908 NCT02563067 NCT04806503 NCT02951312 NCT04003103 NCT04649151 NCT04796896 NCT05975099 NCT00888355 NCT02413372",
    "heart, stroke": "NCT00684515 NCT00852397 NCT02586233 NCT02788747 NCT03198715 NCT03926117 NCT04463251 NCT04848220",
    "hospital": "NCT00421304 NCT01307800 NCT01620528 NCT01931670",
    "fractures": "NCT02578095",
    "infections": "NCT00105183 NCT02504671 NCT02603952 NCT03334851 NCT04315298 NCT03527745 NCT04327388 NCT05616728",
    "progression": "NCT04575597 NCT00565812",
    "relapse": "NCT00264147 NCT00333138 NCT00373295 NCT00624338 NCT00642902 NCT00670449 NCT00879658 NCT00882999 NCT00905450 NCT00561353 NCT00695019 NCT00774397 NCT00882908 NCT00980330 NCT00987337 NCT01725529 NCT00883051 NCT02439320 NCT02605174 NCT03670810 NCT03872453 NCT05399459 NCT02037165 NCT04571385 NCT00915356",
}


def events(R):
    R = R[(R.back != "unmatched") & (R.dose > 0) & (R.se > 0) & ~R.out.str.contains(BAD)].copy()
    R["kind"] = ""
    for k, rx in reversed(KIND):
        R.loc[R.out.str.contains(rx, case=False, regex=True), "kind"] = k
    R = R[R.kind != ""]
    R = R[~((R.kind.isin(["progression"])) & (R.route == "groups"))]
    R = R[
        R.scale.isin(["log ratio", "risk difference", "mean", "difference", "log mean"])
        & ~(
            (R.scale == "mean")
            & R.unit_out.str.contains(r"day|week|month(?!.*(?:rate|event|exac))|unit|score", case=False, regex=True)
            & ~R.unit_out.str.contains(r"rate|event|exac|relaps|per", case=False, regex=True)
        )
    ]
    return R
