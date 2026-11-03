import hashlib
import re
import numpy as np
import pandas as pd
from datasets import load_dataset, concatenate_datasets
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupShuffleSplit

import smartintern_ml as ml

N_PAIRS = 600
MAX_CHARS = 5000
N_BOOT = 1000
TECH_WORDS = ["python", "java", "javascript", "software", "developer", "programming",
              "sql", "backend", "frontend", "full stack", "web development",
              "machine learning", "data scientist", "data analyst", "data engineer",
              "devops", "cloud", "aws", "api", "react", "node.js"]
pattern = re.compile("|".join(re.escape(w) for w in TECH_WORDS), re.I)

ml.load()
print("Scorer threshold:", ml._scorer.threshold)

ds = load_dataset("cnamuangtoun/resume-job-description-fit")
df = concatenate_datasets([ds[k] for k in ds]).to_pandas()
df = df.rename(columns={"resume_text": "resume", "job_description_text": "job"})
df["label"] = df["label"].astype(str).str.lower()
df = df.drop_duplicates().reset_index(drop=True)

# hold out 15% of RESUMES (no resume appears on both sides)
groups = df["resume"].map(lambda t: hashlib.md5(t.encode()).hexdigest())
_, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42).split(df, groups=groups))
ev = df.iloc[test_idx]
ev = ev[ev["job"].map(lambda t: len({m.lower() for m in pattern.findall(t)}) >= 2)]
ev = ev.sample(n=min(N_PAIRS, len(ev)), random_state=42).reset_index(drop=True)
ev["resume"] = ev["resume"].str[:MAX_CHARS]
ev["job"] = ev["job"].str[:MAX_CHARS]
ev["gid"] = ev["resume"].map(lambda t: hashlib.md5(t.encode()).hexdigest())
ev["bucket"] = ev["label"].map(lambda l: "no fit" if "no" in l else ("potential" if "potential" in l else "good"))

cache = {}
def skills(text):
    if text not in cache:
        cache[text] = ml.normalise(ml.extract_skills(text))
    return cache[text]

ev["smart"] = [ml.score(skills(j), skills(r))["match_pct"] for r, j in zip(ev.resume, ev.job)]
tf = TfidfVectorizer(stop_words="english").fit(list(ev.resume) + list(ev.job))
A, B = tf.transform(ev.resume), tf.transform(ev.job)
ev["tfidf"] = [float(cosine_similarity(A[i], B[i])[0, 0]) for i in range(len(ev))]

sub = ev[ev.bucket.isin(["good", "no fit"])].reset_index(drop=True)
y = (sub.bucket == "good").astype(int).values
scores = {
    "SmartIntern": sub.smart.values,
    "SmartIntern any overlap": (sub.smart.values > 0).astype(float),
    "TF-IDF": sub.tfidf.values,
    # hybrid: average of the two rank-percentiles
    "Hybrid (SmartIntern + TF-IDF)": (sub.smart.rank(pct=True) + sub.tfidf.rank(pct=True)).values / 2,
}
print(f"\nPairs: {len(ev)} | good vs no fit: {len(sub)} from {sub.gid.nunique()} resumes")
print("Share of pairs with SmartIntern score 0:", round((ev.smart == 0).mean(), 3))
print("Mean score by label:")
print(ev.groupby("bucket")[["smart", "tfidf"]].mean().round(3).to_string())

# bootstrap over RESUMES (pairs from the same resume are not independent)
rng = np.random.default_rng(42)
members = {g: np.where(sub.gid.values == g)[0] for g in sub.gid.unique()}
keys = list(members)
res = {k: [] for k in scores}
diffs = []
for _ in range(N_BOOT):
    pick = rng.choice(len(keys), size=len(keys), replace=True)
    idx = np.concatenate([members[keys[i]] for i in pick])
    if len(set(y[idx])) < 2:
        continue
    a = {k: roc_auc_score(y[idx], v[idx]) for k, v in scores.items()}
    for k in a:
        res[k].append(a[k])
    diffs.append(a["SmartIntern"] - a["TF-IDF"])

print(f"\nAUC, good vs no fit (95% CI from {len(diffs)} bootstrap resamples):")
for k, v in scores.items():
    lo, hi = np.percentile(res[k], [2.5, 97.5])
    print(f"  {k:32} {roc_auc_score(y, v):.3f}  [{lo:.3f}, {hi:.3f}]")
lo, hi = np.percentile(diffs, [2.5, 97.5])
print(f"\nSmartIntern minus TF-IDF: {roc_auc_score(y, scores['SmartIntern']) - roc_auc_score(y, scores['TF-IDF']):+.3f}  [{lo:+.3f}, {hi:+.3f}]")
print("If the interval includes 0, the difference is not clear at this sample size.")