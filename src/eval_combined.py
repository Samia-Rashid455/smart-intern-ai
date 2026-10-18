import json
import pandas as pd
import spacy
from spacy.tokens import Doc
from spacy.matcher import PhraseMatcher
from spacy.util import filter_spans

from normalisation import VAGUE_PREFIXES

TEST = "data/raw/skillspan_data/test.json"
MASTER = "data/processed/master_skills.csv"
NER_MODEL = "models/ner/model-best"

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

def overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]

nlp = spacy.load(NER_MODEL)
skills = pd.read_csv(MASTER)["skill"].dropna().astype(str).tolist()
skills = [s for s in skills if len(s) > 1 and not s.startswith(VAGUE_PREFIXES)]
matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
matcher.add("SKILL", list(nlp.tokenizer.pipe(skills)))

rows = load_rows(TEST)
systems = ["matcher only", "NER only", "NER + matcher (longest wins)", "NER + matcher (NER priority)"]
tp = {s: 0 for s in systems}
ltp = {s: 0 for s in systems}
pred_n = {s: 0 for s in systems}
gold_n = 0

for r in rows:
    gold = set(get_spans(r["tags_skill"]) + get_spans(r["tags_knowledge"]))
    gold_n += len(gold)
    doc = nlp(Doc(nlp.vocab, words=r["tokens"]))

    ner = {(e.start, e.end) for e in doc.ents}
    mat_spans = filter_spans([doc[s:e] for _, s, e in matcher(doc)])
    mat = {(s.start, s.end) for s in mat_spans}

    longest = filter_spans(list(doc.ents) + [doc[s:e] for s, e in mat])
    longest = {(s.start, s.end) for s in longest}

    priority = set(ner) | {m for m in mat if not any(overlaps(m, n) for n in ner)}

    preds = {
        "matcher only": mat,
        "NER only": ner,
        "NER + matcher (longest wins)": longest,
        "NER + matcher (NER priority)": priority,
    }
    for name, pred in preds.items():
        pred_n[name] += len(pred)
        tp[name] += len(gold & pred)
        ltp[name] += sum(any(overlaps((gs, ge), p) for p in pred) for gs, ge in gold)

print(f"Gold spans: {gold_n}\n")
print(f"{'System':32} {'P':>6} {'R':>6} {'F1':>6} {'Lenient R':>10}")
for s in systems:
    P = tp[s] / pred_n[s] if pred_n[s] else 0
    R = tp[s] / gold_n
    F = 2 * P * R / (P + R) if P + R else 0
    print(f"{s:32} {P:6.3f} {R:6.3f} {F:6.3f} {ltp[s] / gold_n:10.3f}")