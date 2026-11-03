import hashlib
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

import smartintern_ml as ml
from scorer import Scorer

D = os.environ.get("EVAL_DIR", "data/eval")
FINAL = "--final" in sys.argv       # score the TEST postings (once)
AGAIN = "--again" in sys.argv       # only to repeat a final run on purpose
LOCK = f"{D}/final_run_done.txt"
N_BOOT = 2000
K = 5                                # NDCG@5
TOP3_GOAL = 0.6                      # from the protocol, do not change

if FINAL and os.path.exists(LOCK) and not AGAIN:
    raise SystemExit("The final run was already done (final_run_done.txt). Test postings are scored once.")

postings = pd.read_csv(f"{D}/postings.csv")
resumes = pd.read_csv(f"{D}/resumes.csv")
labels = pd.read_csv(f"{D}/labels_final.csv")
labels = labels[labels.label.isin([0, 1, 2])]

# ---- split by POSTING: half tune, half test, fixed seed ----
ids = sorted(postings.posting_id)
random.Random(42).shuffle(ids)
half = len(ids) // 2
split = {p: ("tune" if i < half else "test") for i, p in enumerate(ids)}
if len(ids) < 4:
    split = {p: "all" for p in ids}
    print("NOTE: fewer than 4 postings, so no tune/test split (demo only).")
which = "test" if FINAL else "tune"
pids = [p for p in ids if split[p] in (which, "all")]
print(f"Set: {'FINAL (test postings)' if FINAL else 'TUNE postings'} | postings: {len(pids)}")

# ---- skills, cached by hash (the cache never stores resume text) ----
ml.load()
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

# ---- systems ----
sc_all = Scorer(ml._norm)                                            # shipped
sc_tool = Scorer(ml._norm, use_concept_rules=False)                  # ablation
sc_none = Scorer(ml._norm, use_tool_rules=False, use_concept_rules=False)
print("Scorer threshold:", sc_all.threshold)

ptext = dict(zip(postings.posting_id, postings.text))
rtext = dict(zip(resumes.resume_id, resumes.text))

def words(t):
    return {w for w in re.findall(r"[a-z][a-z+#.\-]*", t.lower()) if w not in ENGLISH_STOP_WORDS and len(w) > 1}

def keyword_score(p, r):
    jw = words(ptext[p])
    return len(jw & words(rtext[r])) / len(jw) if jw else 0.0

tfidf = TfidfVectorizer(stop_words="english").fit(list(postings.text) + list(resumes.text))
tf_sim = cosine_similarity(tfidf.transform(postings.text), tfidf.transform(resumes.text))
pidx = {p: i for i, p in enumerate(postings.posting_id)}
ridx = {r: i for i, r in enumerate(resumes.resume_id)}

def tfidf_score(p, r):
    return float(tf_sim[pidx[p], ridx[r]])

systems = {
    "SmartIntern (all rules, shipped)": lambda p, r: sc_all.score(job_sk[p], cv_sk[r])["match_pct"],
    "Keyword overlap": keyword_score,
    "TF-IDF": tfidf_score,
}
ablation = {
    "SmartIntern, tool rules only": lambda p, r: sc_tool.score(job_sk[p], cv_sk[r])["match_pct"],
    "SmartIntern, no rules": lambda p, r: sc_none.score(job_sk[p], cv_sk[r])["match_pct"],
}

# ---- metrics ----
def dcg(rels):
    return sum((2 ** x - 1) / math.log2(i + 2) for i, x in enumerate(rels))

def metrics(rels):
    ideal = dcg(sorted(rels, reverse=True)[:K])
    nd = dcg(rels[:K]) / ideal if ideal > 0 else None
    hit = float(any(x == 2 for x in rels[:3])) if max(rels) == 2 else None
    return nd, hit

def run(score_fn):
    nd, hit = {}, {}
    for p in pids:
        sub = labels[labels.posting_id == p]
        items = [(r, int(l)) for r, l in zip(sub.resume_id, sub.label)]
        if len(items) < 2:
            continue
        random.Random(42).shuffle(items)                       # random tie-break
        items.sort(key=lambda x: -score_fn(p, x[0]))
        n, h = metrics([l for _, l in items])
        if n is not None: nd[p] = n
        if h is not None: hit[p] = h
    return nd, hit

def run_random():
    nd, hit = {}, {}
    for p in pids:
        sub = labels[labels.posting_id == p]
        base = [int(l) for l in sub.label]
        if len(base) < 2:
            continue
        rng = random.Random(int(hashlib.sha256(p.encode()).hexdigest(), 16) % 10**6)
        ns, hs = [], []
        for _ in range(100):
            rels = base[:]
            rng.shuffle(rels)
            n, h = metrics(rels)
            if n is not None: ns.append(n)
            if h is not None: hs.append(h)
        if ns: nd[p] = float(np.mean(ns))
        if hs: hit[p] = float(np.mean(hs))
    return nd, hit

results = {name: run(fn) for name, fn in systems.items()}
results["Random (100 shuffles)"] = run_random()
abl = {name: run(fn) for name, fn in ablation.items()}

nd_ids = sorted(set.intersection(*[set(v[0]) for v in results.values()]))
hit_ids = sorted(set.intersection(*[set(v[1]) for v in results.values()]))
print(f"Postings used: NDCG {len(nd_ids)}, top-3 {len(hit_ids)} | resumes: {labels.resume_id.nunique()} | pairs: {len(labels[labels.posting_id.isin(pids)])}")
if len(nd_ids) < 5:
    print("WARNING: fewer than 5 postings, so every interval is very wide. State this in the report.")

def arr(name, which_i, ids_):
    return np.array([results[name][which_i][p] for p in ids_])

rng = np.random.default_rng(42)
def boot(ids_, which_i, a, b=None):
    """95% bootstrap interval over postings for the mean of a, or of a minus b."""
    A = arr(a, which_i, ids_)
    B = arr(b, which_i, ids_) if b else 0
    x = A - B
    means = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(N_BOOT)]
    return x.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)

ME = "SmartIntern (all rules, shipped)"
print(f"\n{'System':36} {'NDCG@5 [95% CI]':26} {'Top-3 hit [95% CI]':22}")
for name in results:
    m, lo, hi = boot(nd_ids, 0, name)
    t = boot(hit_ids, 1, name) if hit_ids else (float('nan'),) * 3
    print(f"{name:36} {m:.3f} [{lo:.3f}, {hi:.3f}]    {t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]")

print("\nDifference in NDCG@5, SmartIntern minus baseline:")
verdict = {}
for base in ("Random (100 shuffles)", "Keyword overlap", "TF-IDF"):
    m, lo, hi = boot(nd_ids, 0, ME, base)
    verdict[base] = (m > 0 and lo > 0)
    print(f"  vs {base:24} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  {'clear gain' if verdict[base] else 'not clear'}")
top3 = arr(ME, 1, hit_ids).mean() if hit_ids else 0.0
m_rand = boot(nd_ids, 0, ME, "Random (100 shuffles)")[0]

print("\nAblation (not part of the pass rule), NDCG@5:")
for name, (nd, _) in abl.items():
    ids_ = [p for p in nd_ids if p in nd]
    print(f"  {name:32} {np.mean([nd[p] for p in ids_]):.3f}")

if m_rand <= 0:
    result = "FAIL: SmartIntern does not beat random ranking."
elif all(verdict.values()) and top3 >= TOP3_GOAL:
    result = "PASS: beats random, keyword overlap and TF-IDF with clear intervals, and top-3 hit rate is at least 0.6."
elif verdict["Random (100 shuffles)"] and verdict["Keyword overlap"]:
    result = ("PARTIAL: beats random and keyword overlap but not TF-IDF (or top-3 hit rate is below 0.6). "
              "Report that TF-IDF should order applicants and that the skill gap is the value of SmartIntern.")
else:
    result = "INCONCLUSIVE: an interval includes zero. Report it as inconclusive."
print(f"\nTop-3 hit rate of SmartIntern: {top3:.3f} (goal {TOP3_GOAL})")
print("RULE RESULT:", result)

if FINAL:
    open(LOCK, "w").write(time.strftime("final run done %Y-%m-%d %H:%M:%S\n"))
    print("Locked: the test postings are now spent.")
