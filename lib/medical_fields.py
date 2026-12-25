"""Fields of medicine: words looked for in the conditions and the title of a trial. The first match counts."""

FIELDS = [
    ("Diabetes", r"diabet|glyc|hba1c"),
    ("Overweight", r"obes|overweight"),
    ("Blood fats", r"cholest|lipid|triglycer|dyslip"),
    ("Blood pressure", r"hypertens(?!.*pulm)"),
    ("Lungs", r"asthma|copd|pulmonary|bronch|cystic fib"),
    ("Skin", r"psoria|dermat|eczema|acne|urticar|rosacea|alopec|hidraden|prurit|skin"),
    ("Joints", r"arthrit|spondyl|gout|lupus|osteoarth"),
    ("Pain, migraine", r"pain|migraine|headache|fibromyal|neuralg|dysmenorr"),
    ("Mental illness", r"depress|schizo|bipolar|anxiety|adhd|attention|psychos|autis|ptsd"),
    ("Sleep", r"insomn|sleep|narcol|apnea|restless"),
    ("Brain and nerves", r"parkins|epilep|seizure|multiple scler|alzheim|dement|huntingt|neuropath|spastic"),
    ("Stomach and gut", r"colitis|crohn|bowel|constip|reflux|gastr|nausea|vomit|ulcer"),
    ("Infections", r"infect|hiv|hepatitis|influenza|covid|malaria|vaccin|virus|bacter|herpes"),
    ("Bladder, prostate", r"bladder|prostat|incontin|urina|nocturia"),
    ("Women's health", r"menopaus|vasomotor|endometrio|fibroid|contracep|vagin"),
    ("Blood, kidneys", r"anemia|anaemia|kidney|thrombo|hyperkal|hyperphos|hemoph|venous"),
    ("Eyes", r"glauc|ocular|macular|eye|conjunct|uveit"),
    ("Bones", r"osteopor|bone"),
    ("Allergy", r"allerg|rhinit|pollen"),
]
