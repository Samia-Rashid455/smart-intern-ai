import pandas as pd

P = "data/eval/norm_labels_review.csv"
d = pd.read_csv(P, encoding="utf-8")
m = set(pd.read_csv("data/processed/master_skills.csv")["skill"]
        .dropna().astype(str).str.lower().str.strip())

def in_master(r):
    r = str(r).lower().strip()
    for c in (r, r[:-1] if r.endswith("s") else None, r.replace(" ", "")):
        if c and c in m:
            return c
    return None

want = {"javascript)": "javascript", "react native applications": "react native",
        "react native best practices": "react native", "agile-": "agile",
        "aws serverless": "aws lambda", "aws lambda": "aws lambda",
        "android studio": "android studio"}

fixed = filled = 0
for i, row in d.iterrows():
    r = str(row["raw_phrase"]).lower().strip()
    cur = "" if pd.isna(row["correct_skill"]) else str(row["correct_skill"]).strip()
    if cur == "":
        c = "google maps api" if r.startswith("google maps api") else want.get(r)
        d.at[i, "correct_skill"] = c if (c and c in m) else "none"
        filled += 1
    elif cur == "none":
        c = in_master(r)
        if c:
            d.at[i, "correct_skill"] = c
            fixed += 1

d.to_csv(P, index=False, encoding="utf-8")
print("filled:", filled, " none->skill:", fixed)
print("none:", int((d["correct_skill"] == "none").sum()), " total rows:", len(d))