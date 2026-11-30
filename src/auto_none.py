import re
import pandas as pd

PATH = "data/eval/norm_labels_review.csv"
d = pd.read_csv(PATH, encoding="utf-8")

master = (
    pd.read_csv("data/processed/master_skills.csv")["skill"]
    .dropna().astype(str).str.lower().str.strip()
)
names = sorted({s for s in master if len(s) > 2}, key=len, reverse=True)
pat = re.compile(r"\b(" + "|".join(re.escape(s) for s in names) + r")\b")

empty = d["correct_skill"].isna() | (d["correct_skill"].astype(str).str.strip() == "")
hit = d["raw_phrase"].astype(str).str.lower().apply(lambda t: bool(pat.search(t)))

d.loc[empty & ~hit, "correct_skill"] = "none"
d.to_csv(PATH, index=False, encoding="utf-8")

print("auto none:", int((empty & ~hit).sum()))
print("left for you:", int((empty & hit).sum()))