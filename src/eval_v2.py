import json, os, random, re, sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import cohen_kappa_score
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, "src")
from freeze import check

D = os.environ.get("EVAL_DIR", "data/eval")
K, N_BOOT = 5, 2000
MARGIN_ND, MARGIN_T3, T3_OVER_RANDOM = 0.05, 0.10, 0.15      # proposed in protocol v2, section 12

if not os.path.exists(f"{D}/SIGNED_OFF.txt"):
    raise SystemExit("STOPPED: no SIGNED_OFF.txt. The supervisor has not signed the success rule.")
if not check():
    raise SystemExit("STOPPED: frozen files changed. Settings must stay frozen.")

import smartintern_ml as ml
posts, res = pd.read_csv(f"{D}/postings.csv"), pd.read_csv(f"{D}/resumes.csv")
lab = pd.read_csv(f"{D}/labels_final.csv")
pt, rt = dict(zip(posts.posting_id, posts.text)), dict(zip(res.resume_id, res.text))

if os.path.exists(f"{D}/labels_a.csv") and os.path.exists(f"{D}/labels_b.csv"):
    a, b = pd.read_csv(f"{D}/labels_a.csv"), pd.read_csv(f"{D}/labels_b.csv")
    m = a.merge(b, on=["posting_id", "resume_id"])
    kw = cohen_kappa_score(m.label_x, m.label_y, weights="quadratic")
    print(f"Weighted kappa of the two labellers: {kw:.3f}")
    EXPLORATORY = kw < 0.6
    if EXPLORATORY: print("*** kappa below 0.6: results are EXPLORATORY ONLY, no pass or fail claim ***")
else:
    EXPLORATORY = True; print("*** labels_a/labels_b not found, kappa unknown: EXPLORATORY ONLY ***")

ml.load()
js = {p: ml.normalise(ml.extract_skills(t)) for p, t in pt.items()}
cs = {r: ml.normalise(ml.extract_skills(t)) for r, t in rt.items()}
tf = TfidfVectorizer(stop_words="english").fit(list(pt.values()) + list(rt.values()))
tsim = cosine_similarity(tf.transform(list(pt.values())), tf.transform(list(rt.values())))
pi, ri = {p: i for i, p in enumerate(pt)}, {r: i for i, r in enumerate(rt)}
words = lambda t: {w for w in re.findall(r"[a-z][a-z+#.\-]*", t.lower()) if w not in ENGLISH_STOP_WORDS and len(w) > 1}
def kw_score(p, r):
    jw = words(pt[p]); return len(jw & words(rt[r])) / len(jw) if jw else 0.0

def dcg(x): return sum((2 ** v - 1) / np.log2(i + 2) for i, v in enumerate(x))
def metr(rels):
    ideal = dcg(sorted(rels, reverse=True)[:K])
    return (dcg(rels[:K]) / ideal if ideal > 0 else np.nan, float(any(v == 2 for v in rels[:3])) if max(rels) == 2 else np.nan)

pids = sorted(lab.posting_id.unique())
SYS = ["SmartIntern", "Keyword overlap", "TF-IDF", "Hybrid", "Random"]
nd, t3 = {s: [] for s in SYS}, {s: [] for s in SYS}
for p in pids:
    sub = lab[lab.posting_id == p]; rs = list(sub.resume_id); y = list(sub.label)
    si = np.array([ml.score(js[p], cs[r])["match_pct"] for r in rs], float)
    tfv = np.array([tsim[pi[p], ri[r]] for r in rs]); kwv = np.array([kw_score(p, r) for r in rs])
    pct = lambda v: (rankdata(v) - 1) / max(len(v) - 1, 1)
    sc = {"SmartIntern": si, "Keyword overlap": kwv, "TF-IDF": tfv, "Hybrid": (pct(si) + pct(tfv)) / 2 + 1e-6 * pct(tfv)}
    rng = random.Random(7)
    for s, v in sc.items():
        order = list(range(len(rs))); rng.shuffle(order); order.sort(key=lambda i: -v[i])   # random tie-break
        n_, t_ = metr([y[i] for i in order]); nd[s].append(n_); t3[s].append(t_)
    rr = [metr(random.Random(k).sample(y, len(y))) for k in range(1000)]
    nd["Random"].append(np.nanmean([x[0] for x in rr])); t3["Random"].append(np.nanmean([x[1] for x in rr]))

ok = [i for i in range(len(pids)) if all(not np.isnan(nd[s][i]) for s in SYS)]
ok3 = [i for i in range(len(pids)) if all(not np.isnan(t3[s][i]) for s in SYS)]
ND = {s: np.array(nd[s])[ok] for s in SYS}; T3 = {s: np.array(t3[s])[ok3] for s in SYS}
rng = np.random.default_rng(42)
bi, bi3 = rng.integers(0, len(ok), (N_BOOT, len(ok))), rng.integers(0, len(ok3), (N_BOOT, len(ok3)))
ci = lambda x, idx: tuple(np.percentile(x[idx].mean(1), [2.5, 97.5]))
print(f"\nPostings: {len(pids)} (NDCG {len(ok)}, top-3 {len(ok3)}) | resumes: {lab.resume_id.nunique()} | pairs: {len(lab)}")
print(f"{'System':16} {'NDCG@5 [95% CI]':26} {'Top-3 hit [95% CI]'}")
for s in SYS:
    print(f"{s:16} {ND[s].mean():.3f} [{ci(ND[s], bi)[0]:.3f}, {ci(ND[s], bi)[1]:.3f}]    {T3[s].mean():.3f} [{ci(T3[s], bi3)[0]:.3f}, {ci(T3[s], bi3)[1]:.3f}]")

def outcome(lo, hi, mar): return "WIN" if lo > 0 else "LOSS" if hi < 0 else "TIE" if -mar <= lo and hi <= mar else "INCONCLUSIVE"
res_ = {}
print("\nSmartIntern minus comparator (NDCG@5):")
for c in ["Random", "Keyword overlap", "TF-IDF", "Hybrid"]:
    d = ND["SmartIntern"] - ND[c]; lo, hi = ci(d, bi); res_[c] = outcome(lo, hi, MARGIN_ND)
    print(f"  vs {c:16} {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  {res_[c]}")
d = T3["SmartIntern"] - T3["Random"]; lo, hi = ci(d, bi3)
t3_ok = d.mean() >= T3_OVER_RANDOM and lo > 0
print(f"Top-3 over random: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  target >= {T3_OVER_RANDOM} with lower bound > 0: {'MET' if t3_ok else 'NOT MET'}")

if res_["TF-IDF"] == "LOSS" or res_["Hybrid"] == "LOSS":
    verdict = "A text-similarity ordering (TF-IDF or hybrid) ranks applicants better. Recommend it for ordering; the skill gap list is the main value of SmartIntern."
elif res_["Random"] == "WIN" and res_["Keyword overlap"] == "WIN" and t3_ok:
    verdict = "The skill-based ranking is SUPPORTED."
else:
    verdict = "INCONCLUSIVE or exploratory."
print("\nVERDICT:", verdict + ("  [EXPLORATORY: low or unknown kappa]" if EXPLORATORY else ""))

if os.path.exists(f"{D}/skill_truth.csv"):         # columns: posting_id, resume_id, skill, covered (1 = CV shows or lists it)
    tr = pd.read_csv(f"{D}/skill_truth.csv"); rows = []
    for (p, r), g in tr.groupby(["posting_id", "resume_id"]):
        M = set(ml.score(js[p], cs[r])["matched"]) & set(g.skill); C = set(g[g.covered == 1].skill)
        rows.append((p, len(M & C), len(M), len(C)))
    G = pd.DataFrame(rows, columns=["p", "tp", "m", "c"]); P = sorted(G.p.unique())
    def pr(sel):
        x = G[G.p.isin(sel)]; return x.tp.sum() / max(x.m.sum(), 1), x.tp.sum() / max(x.c.sum(), 1)
    boots = np.array([pr([P[i] for i in np.random.default_rng(k).integers(0, len(P), len(P))]) for k in range(1000)])
    (p0, r0), (pl, rl), (ph, rh) = pr(P), np.percentile(boots, 2.5, 0), np.percentile(boots, 97.5, 0)
    print(f"\nGAP ACCURACY on {len(G)} pairs: matched precision {p0:.3f} [{pl:.3f}, {ph:.3f}], matched recall {r0:.3f} [{rl:.3f}, {rh:.3f}]  (proposed targets >= 0.70)")
    print(f"False-gap rate (CV covers it, system says missing): {1 - r0:.3f}")