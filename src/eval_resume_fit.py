import hashlib
import numpy as np
import pandas as pd
from datasets import load_dataset, concatenate_datasets
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupShuffleSplit

import smartintern_ml as ml

N_PAIRS = 600          # lower this if it runs too slowly
MAX_CHARS = 5000       # truncate very long texts for speed

ds = load_dataset("cnamuangtoun/resume-job-description-fit")
df = concatenate_datasets([ds[k] for k in ds]).to_pandas()
print("Columns:", list(df.columns), "rows:", len(df))

def find(word):
    c = [x for x in df.columns if word in x.lower()]
    assert c, f"No column containing '{word}'. Paste the column list to me."
    return c[0]

rcol, jcol, lcol = find("resume"), find("job"), find("label")
df = df[[rcol, jcol, lcol]].rename(columns={rcol: "resume", jcol: "job", lcol: "label"})
df["label"] = df["label"].astype(str).str.lower()
print(df["label"].value_counts().to_string())

# ---- re-split by resume: use a held-out 15% of resumes ----
df = df.drop_duplicates().reset_index(drop=True)
groups = df["resume"].map(lambda t: hashlib.md5(t.encode()).hexdigest())
_, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
                   .split(df, groups=groups))
ev = df.iloc[test_idx]
ev = ev.sample(n=min(N_PAIRS, len(ev)), random_state=42).reset_index(drop=True)
ev["resume"] = ev["resume"].str[:MAX_CHARS]
ev["job"] = ev["job"].str[:MAX_CHARS]
print(f"\nEvaluating {len(ev)} pairs from {ev['resume'].nunique()} resumes\n")

def bucket(l):
    if "no" in l:
        return "no fit"
    if "potential" in l:
        return "potential"
    return "good"
ev["bucket"] = ev["label"].map(bucket)

# ---- SmartIntern scores (skills extracted once per unique text) ----
cache = {}
def skills(text):
    if text not in cache:
        cache[text] = ml.normalise(ml.extract_skills(text))
    return cache[text]

ev["smart"] = [ml.score(skills(j), skills(r))["match_pct"] for r, j in zip(ev.resume, ev.job)]

# ---- TF-IDF baseline ----
tf = TfidfVectorizer(stop_words="english").fit(list(ev.resume) + list(ev.job))
A, B = tf.transform(ev.resume), tf.transform(ev.job)
ev["tfidf"] = [float(cosine_similarity(A[i], B[i])[0, 0]) for i in range(len(ev))]

# ---- results ----
print("Mean score by label:")
print(ev.groupby("bucket")[["smart", "tfidf"]].mean().round(3).to_string())

sub = ev[ev.bucket.isin(["good", "no fit"])]
y = (sub.bucket == "good").astype(int)
print(f"\nAUC good vs no fit ({len(sub)} pairs):")
print(f"  SmartIntern skills: {roc_auc_score(y, sub.smart):.3f}")
print(f"  TF-IDF baseline:    {roc_auc_score(y, sub.tfidf):.3f}")

m = ev.groupby("bucket")["smart"].mean()
if {"good", "potential", "no fit"} <= set(m.index):
    print("\nOrder good > potential > no fit:", m["good"] > m["potential"] > m["no fit"])

ev.drop(columns=["resume", "job"]).to_csv("data/eval/resume_fit_scores.csv", index=False)
