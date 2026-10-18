import os
import re
import pandas as pd

ESCO = "data/raw/esco_digital.csv"      # ICT-only ESCO skills
ONET = "data/raw/onet_technology.csv"   # O*NET Software Skills
OUT = "data/processed/master_skills.csv"

EXTRA = ["java", "machine learning", "pandas", "python", "scikit-learn", "sql",
         "docker", "git", "rest api", "react", "node.js", "fastapi", "tensorflow",
         "pytorch", "kubernetes", "aws", "javascript", "typescript"]

def clean(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()

skills = set()

# ---- ESCO digital skills ----
esco = pd.read_csv(ESCO, encoding="utf-8")
print("ESCO columns:", list(esco.columns), "rows:", len(esco))
n = len(skills)
skills.update(clean(x) for x in esco["preferredLabel"].dropna())
if "altLabels" in esco.columns:
    for cell in esco["altLabels"].dropna():
        skills.update(clean(x) for x in re.split(r"[\n|;]", str(cell)) if x.strip())
print("From ESCO:", len(skills) - n)

# ---- O*NET software skills ----
onet = pd.read_csv(ONET, encoding="utf-8")
print("O*NET columns:", list(onet.columns), "rows:", len(onet))
n = len(skills)
skills.update(clean(x) for x in onet["Workplace Example"].dropna())
print("From O*NET:", len(skills) - n)

skills.update(clean(x) for x in EXTRA)

# ---- clean up ----
skills = {s for s in skills if 2 <= len(s) <= 40 and not s.isdigit()}
BLOCK = {"go", "it", "or", "be", "do", "id", "ms"}
skills -= BLOCK

os.makedirs("data/processed", exist_ok=True)
pd.DataFrame(sorted(skills), columns=["skill"]).to_csv(OUT, index=False)
print("Saved", len(skills), "skills to", OUT)