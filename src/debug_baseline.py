import json
import pandas as pd
import spacy
from collections import Counter
from spacy.matcher import PhraseMatcher
from spacy.tokens import Doc
from spacy.util import filter_spans

TEST = "data/raw/skillspan_data/test.json"
MASTER = "data/processed/master_skills.csv"

# ---- 1. load test file (list or JSON-lines) ----
text = open(TEST, encoding="utf-8").read().strip()
try:
    data = json.loads(text)
except json.JSONDecodeError:
    data = [json.loads(l) for l in text.splitlines() if l.strip()]
if isinstance(data, dict):
    print("Top-level keys:", list(data.keys()))
    raise SystemExit("File is a dict; paste these keys to me.")
print("Rows:", len(data))
print("Row keys:", list(data[0].keys()))
print("Sources:", Counter(r.get("source") for r in data))
tag_vals = Counter(t for r in data for t in r["tags_skill"] + r["tags_knowledge"])
print("Tag values:", tag_vals)

# ---- 2. master skills ----
master = pd.read_csv(MASTER)
print("Master columns:", list(master.columns), "rows:", len(master))
skills = master.iloc[:, 0].dropna().astype(str).str.lower().str.strip()
skills = [s for s in skills if len(s) > 1]
print("Sample skills:", skills[:8])

# ---- 3. gold spans (token indices) ----
def get_spans(tags):
    spans, start = [], None
    for i, t in enumerate(tags):
        t = str(t)
        if t.startswith("B"):
            if start is not None: spans.append((start, i))
            start = i
        elif t.startswith("I"):
            if start is None: start = i
        else:
            if start is not None: spans.append((start, i)); start = None
    if start is not None: spans.append((start, len(tags)))
    return spans

# ---- 4. predictions ----
nlp = spacy.blank("en")
matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
matcher.add("SKILL", [nlp.make_doc(s) for s in skills])

tp = fp = fn = ltp = 0
gold_total = pred_total = 0
for r in data:
    if r.get("source") != "tech":
        continue
    doc = Doc(nlp.vocab, words=r["tokens"])
    gold = set(get_spans(r["tags_skill"]) + get_spans(r["tags_knowledge"]))
    spans = filter_spans([doc[s:e] for _, s, e in matcher(doc)])
    pred = {(sp.start, sp.end) for sp in spans}
    gold_total += len(gold); pred_total += len(pred)
    tp += len(gold & pred)
    ltp += sum(any(ps < ge and gs < pe for ps, pe in pred) for gs, ge in gold)

P = tp / pred_total if pred_total else 0
R = tp / gold_total if gold_total else 0
F = 2*P*R/(P+R) if P+R else 0
LR = ltp / gold_total if gold_total else 0
print(f"\nGold spans: {gold_total}   Predicted spans: {pred_total}")
print(f"STRICT  P={P:.3f} R={R:.3f} F1={F:.3f}")
print(f"LENIENT recall (any overlap) = {LR:.3f}")