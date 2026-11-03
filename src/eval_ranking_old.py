import json, math, os, random
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import smartintern_ml as ml

D = "data/eval"
postings = pd.read_csv(f"{D}/postings.csv")
resumes = pd.read_csv(f"{D}/resumes.csv")
labels = pd.read_csv(f"{D}/labels_final.csv")

# ---- split by POSTING (half tune, half test), fixed seed ----
ids = sorted(postings.posting_id)
random.Random(42).shuffle(ids)
half = len(ids) // 2
split = {p: ("tune" if i < half else "test") for i, p in enumerate(ids)}
if len(ids) < 4:
    split = {p: "all" for p in ids}          # demo data is too small to split

# ---- extract skills once per text (cached) ----
cache_file = f"{D}/skills_cache.json"
cache = json.load(open(cache_file)) if os.path.exists(cache_file) else {}

def skills_of(key, text):
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if key not in cache or cache[key].get("hash") != h:
        cache[key] = {"hash": h, "skills": ml.normalise(ml.extract_skills(text))}
    return cache[key]["skills"]

job_sk = {r.posting_id: skills_of("P:" + r.posting_id, r.text) for r in postings.itertuples()}
cv_sk = {r.resume_id: skills_of("R:" + r.resume_id, r.text) for r in resumes.itertuples()}
json.dump(cache, open(cache_file, "w"))

# ---- scores ----
tfidf = TfidfVectorizer(stop_words="english").fit(list(postings.text) + list(resumes.text))
P = tfidf.transform(postings.text)
R = tfidf.transform(resumes.text)
tf_sim = cosine_similarity(P, R)
pidx = {p: i for i, p in enumerate(postings.posting_id)}
ridx = {r: i for i, r in enumerate(resumes.resume_id)}

def smart_score(p, r):
    return ml.score(job_sk[p], cv_sk[r])["match_pct"]

def tfidf_score(p, r):
    return float(tf_sim[pidx[p], ridx[r]])

# ---- metrics ----
def dcg(rels):
    return sum((2 ** x - 1) / math.log2(i + 2) for i, x in enumerate(rels))

def evaluate(score_fn, posting_ids):
    ndcg, hit3, mrr, rho = [], [], [], []
    rng = random.Random(42)
    for p in posting_ids:
        sub = labels[labels.posting_id == p]
        if sub.empty:
            continue
        items = [(r, int(l)) for r, l in zip(sub.resume_id, sub.label)]
        rng.shuffle(items)                                   # random tie-break
        items.sort(key=lambda x: -score_fn(p, x[0]))         # stable sort
        rels = [l for _, l in items]
        ideal = sorted(rels, reverse=True)
        if dcg(ideal) > 0:
            ndcg.append(dcg(rels) / dcg(ideal))
        if max(rels) == 2:
            hit3.append(any(x == 2 for x in rels[:3]))
            mrr.append(next(1 / (i + 1) for i, x in enumerate(rels) if x == 2))
        if len(set(rels)) > 1 and len(set(score_fn(p, r) for r, _ in items)) > 1:
            rho.append(spearmanr([score_fn(p, r) for r, _ in items], [l for _, l in items])[0])
    f = lambda v: round(float(np.mean(v)), 3) if v else float("nan")
    return {"postings": len(ndcg), "NDCG": f(ndcg), "top3_hit": f(hit3), "MRR": f(mrr), "Spearman": f(rho)}

rows = []
for name, fn in (("TF-IDF baseline", tfidf_score), ("SmartIntern skills", smart_score)):
    for sp in sorted(set(split.values())):
        pids = [p for p in ids if split[p] == sp]
        rows.append({"system": name, "split": sp, **evaluate(fn, pids)})
print(pd.DataFrame(rows).to_string(index=False))