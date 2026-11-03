import hashlib
import re
import pandas as pd
from datasets import load_dataset, concatenate_datasets
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupShuffleSplit

import smartintern_ml as ml

N_PAIRS = 600
MAX_CHARS = 5000

# Rough CS filter on the JOB text. Report this word list in your write-up.
TECH_WORDS = ["python", "java", "javascript", "software", "developer", "programming",
              "sql", "backend", "frontend", "full stack", "web development",
              "machine learning", "data scientist", "data analyst", "data engineer",
              "devops", "cloud", "aws", "api", "react", "node.js"]
pattern = re.compile("|".join(re.escape(w) for w in TECH_WORDS), re.I)

ds = load_dataset("cnamuangtoun/resume-job-description-fit")
df = concatenate_datasets([ds[k] for k in ds]).to_pandas()
df = df.rename(columns={"resume_text": "resume", "job_description_text": "job"})
df["label"] = df["label"].astype(str).str.lower()
df = df.drop_duplicates().reset_index(drop=True)

# re-split by resume, hold out 15% of resumes
groups = df["resume"].map(lambda t: hashlib.md5(t.encode()).hexdigest())
_, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42).split(df, groups=groups))
ev = df.iloc[test_idx]

# CS filter: job text must contain at least 2 different tech words
def n_tech(t):
    return len({m.lower() for m in pattern.findall(t)})
ev = ev[ev["job"].map(n_tech) >= 2]
print("Held-out pairs after CS filter:", len(ev), "| label counts:")
print(ev["label"].value_counts().to_string())

ev = ev.sample(n=min(N_PAIRS, len(ev)), random_state=42).reset_index(drop=True)
ev["resume"] = ev["resume"].str[:MAX_CHARS]
ev["job"] = ev["job"].str[:MAX_CHARS]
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

print("\nMean score by label:")
print(ev.groupby("bucket")[["smart", "tfidf"]].mean().round(3).to_string())
print("\nShare of pairs with score 0 (SmartIntern):")
print(ev.groupby("bucket")["smart"].apply(lambda s: (s == 0).mean()).round(3).to_string())

sub = ev[ev.bucket.isin(["good", "no fit"])]
y = (sub.bucket == "good").astype(int)
if y.nunique() == 2:
    print(f"\nAUC good vs no fit ({len(sub)} pairs):")
    print(f"  SmartIntern score:      {roc_auc_score(y, sub.smart):.3f}")
    print(f"  SmartIntern any overlap: {roc_auc_score(y, (sub.smart > 0).astype(int)):.3f}")
    print(f"  TF-IDF baseline:        {roc_auc_score(y, sub.tfidf):.3f}")