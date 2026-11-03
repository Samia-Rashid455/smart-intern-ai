import hashlib
import re
import pandas as pd
from datasets import load_dataset, concatenate_datasets
from sklearn.model_selection import GroupShuffleSplit

import smartintern_ml as ml

N = 200
TECH = ["python", "java", "javascript", "software", "developer", "programming", "sql", "backend",
        "frontend", "full stack", "web development", "machine learning", "data scientist",
        "data analyst", "data engineer", "devops", "cloud", "aws", "api", "react", "node.js"]
pat = re.compile("|".join(re.escape(w) for w in TECH), re.I)

ds = load_dataset("cnamuangtoun/resume-job-description-fit")
df = concatenate_datasets([ds[k] for k in ds]).to_pandas()
df = df.rename(columns={"resume_text": "resume", "job_description_text": "job"})
df["label"] = df["label"].astype(str).str.lower()
df = df.drop_duplicates().reset_index(drop=True)
groups = df["resume"].map(lambda t: hashlib.md5(t.encode()).hexdigest())
_, idx = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42).split(df, groups=groups))
ev = df.iloc[idx]
ev = ev[ev["job"].map(lambda t: len({m.lower() for m in pat.findall(t)}) >= 2)]
ev = ev.sample(n=min(N, len(ev)), random_state=7)

cache = {}
def skills(t):
    if t not in cache:
        cache[t] = ml.normalise(ml.extract_skills(t[:5000]))
    return cache[t]

rows = []
for r in ev.itertuples():
    js, rs = skills(r.job), skills(r.resume)
    rows.append((r.label, js, rs, ml.score(js, rs)["match_pct"]))
d = pd.DataFrame(rows, columns=["label", "job_sk", "res_sk", "score"])
d["n_job"] = d.job_sk.map(len)
d["n_res"] = d.res_sk.map(len)

zero = d[d.score == 0]
print(f"Pairs: {len(d)} | score 0: {len(zero)} ({len(zero)/len(d):.0%})")
print("  job has no skills found:          ", int((zero.n_job == 0).sum()))
print("  resume has no skills found:       ", int((zero.n_res == 0).sum()))
print("  both have skills, no overlap:     ", int(((zero.n_job > 0) & (zero.n_res > 0)).sum()))
print(f"\nAverage skills found: job {d.n_job.mean():.1f}, resume {d.n_res.mean():.1f}")

ex = zero[(zero.n_job > 0) & (zero.n_res > 0) & zero.label.str.contains("good")].head(5)
print("\n=== 'Good fit' pairs with score 0 (first 5) ===")
for r in ex.itertuples():
    print("\nJOB skills:   ", r.job_sk[:25])
    print("RESUME skills:", r.res_sk[:25])