import json
import re
import sys
from collections import Counter

sys.path.insert(0, "src")
import smartintern_ml as ml
from cleaning import clean_phrase
from spacy.util import filter_spans

DEV = "data/raw/skillspan_data/test.json"


def load_rows(path):
    text = open(path, encoding="utf-8").read().strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = [json.loads(l) for l in text.splitlines() if l.strip()]
    return [r for r in data if r.get("source") == "tech"]


def get_spans(tags):
    spans, start = [], None
    for i, t in enumerate(tags):
        t = str(t)
        if t.startswith("B"):
            if start is not None:
                spans.append((start, i))
            start = i
        elif t.startswith("I"):
            if start is None:
                start = i
        else:
            if start is not None:
                spans.append((start, i))
                start = None
    if start is not None:
        spans.append((start, len(tags)))
    return spans


def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


ml.load()
rows = load_rows(DEV)
texts = [" ".join(r["tokens"]) for r in rows]
gold = [{norm(" ".join(r["tokens"][s:e]))
         for s, e in get_spans(r["tags_skill"]) + get_spans(r["tags_knowledge"])}
        for r in rows]
docs = list(ml._nlp.pipe(texts))


def phrases(doc, use_matcher, clean):
    spans = list(doc.ents)
    if use_matcher:
        spans += [doc[s:e] for _, s, e in ml._matcher(doc)]
    out = set()
    for sp in filter_spans(spans):
        t = clean_phrase(sp.text, known=ml._known) if clean else norm(sp.text)
        if t:
            out.add(t)
    return out


def related(a, b):
    return a == b or (len(a) > 2 and a in b) or (len(b) > 2 and b in a)


def evaluate(preds):
    tp = pn = gn = cov = sup = 0
    for p, g in zip(preds, gold):
        pn += len(p)
        gn += len(g)
        tp += len(p & g)
        cov += sum(any(related(x, y) for y in p) for x in g)
        sup += sum(any(related(x, y) for y in g) for x in p)
    P = tp / pn if pn else 0
    R = tp / gn if gn else 0
    F = 2 * P * R / (P + R) if P + R else 0
    return P, R, F, (sup / pn if pn else 0), (cov / gn if gn else 0)


configs = [
    ("NER only, no cleaning", False, False),
    ("NER only, with cleaning", False, True),
    ("NER + matcher, no cleaning", True, False),
    ("NER + matcher, with cleaning (SHIPPED)", True, True),
]
print(f"TEST sentences: {len(rows)} | gold phrases: {sum(len(g) for g in gold)}")
print(f"{'System':42} {'P':>6} {'R':>6} {'F1':>6} {'LenientP':>9} {'LenientR':>9}")
results = {}
for name, use_matcher, clean in configs:
    preds = [phrases(d, use_matcher, clean) for d in docs]
    results[name] = preds
    P, R, F, LP, LR = evaluate(preds)
    print(f"{name:42} {P:6.3f} {R:6.3f} {F:6.3f} {LP:9.3f} {LR:9.3f}")

a = results["NER + matcher, no cleaning"]
b = results["NER + matcher, with cleaning (SHIPPED)"]
lost = Counter()
for pa, pb, g in zip(a, b, gold):
    for t in (pa & g) - pb:
        lost[t] += 1
print("\nGold phrases the cleaning rules REMOVED or CHANGED (most common first):")
for t, n in lost.most_common(20):
    print(f"  {n:3d}  {t}")
    # ---- fair view: only phrases of 4 words or fewer (the ones that can match a resume skill) ----
gold = [{g for g in gs if len(g.split()) <= 4} for gs in gold]
print(f"\nSHORT PHRASES ONLY (4 words or fewer). Gold phrases: {sum(len(g) for g in gold)}")
print(f"{'System':42} {'P':>6} {'R':>6} {'F1':>6} {'LenientP':>9} {'LenientR':>9}")
for name, preds in results.items():
    short_preds = [{p for p in ps if len(p.split()) <= 4} for ps in preds]
    P, R, F, LP, LR = evaluate(short_preds)
    print(f"{name:42} {P:6.3f} {R:6.3f} {F:6.3f} {LP:9.3f} {LR:9.3f}")
