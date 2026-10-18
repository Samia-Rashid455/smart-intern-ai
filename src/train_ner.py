import json
import subprocess
import sys
import os
import spacy
from spacy.tokens import Doc, DocBin
from spacy.util import filter_spans

RAW = "data/raw/skillspan_data"
OUT = "data/processed"
MODEL_DIR = "models/ner"
CONFIG = "configs/config.cfg"

def load(path):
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

def make_doc(nlp, row):
    words = row["tokens"]
    doc = Doc(nlp.vocab, words=words)
    spans = [doc[s:e] for s, e in get_spans(row["tags_skill"]) + get_spans(row["tags_knowledge"])]
    spans = [doc.char_span(sp.start_char, sp.end_char, label="SKILL") or
             spacy.tokens.Span(doc, sp.start, sp.end, label="SKILL") for sp in spans]
    doc.ents = filter_spans(spans)  # merge Skill+Knowledge; keep longest if they overlap
    return doc

def to_docbin(nlp, split, name):
    rows = load(f"{RAW}/{split}.json")
    db = DocBin()
    n_ents = 0
    for r in rows:
        d = make_doc(nlp, r)
        n_ents += len(d.ents)
        db.add(d)
    os.makedirs(OUT, exist_ok=True)
    db.to_disk(f"{OUT}/{name}.spacy")
    print(f"{name}: {len(rows)} sentences, {n_ents} SKILL spans")

def build():
    nlp = spacy.blank("en")
    to_docbin(nlp, "train", "train")
    to_docbin(nlp, "dev", "dev")

def train():
    os.makedirs("configs", exist_ok=True)
    py = sys.executable
    subprocess.run([py, "-m", "spacy", "init", "config", CONFIG,
                    "--lang", "en", "--pipeline", "ner",
                    "--optimize", "efficiency", "--force"], check=True)
    subprocess.run([py, "-m", "spacy", "train", CONFIG,
                    "--output", MODEL_DIR,
                    "--paths.train", f"{OUT}/train.spacy",
                    "--paths.dev", f"{OUT}/dev.spacy",
                    "--training.max_steps", "8000"], check=True)

def evaluate():
    nlp = spacy.load(f"{MODEL_DIR}/model-best")
    rows = load(f"{RAW}/test.json")
    tp = ltp = gold_total = pred_total = 0
    for r in rows:
        gold = set(get_spans(r["tags_skill"]) + get_spans(r["tags_knowledge"]))
        doc = nlp(Doc(nlp.vocab, words=r["tokens"]))   # keep SkillSpan tokens
        pred = {(e.start, e.end) for e in doc.ents}
        gold_total += len(gold)
        pred_total += len(pred)
        tp += len(gold & pred)
        ltp += sum(any(ps < ge and gs < pe for ps, pe in pred) for gs, ge in gold)
    P = tp / pred_total if pred_total else 0
    R = tp / gold_total if gold_total else 0
    F = 2 * P * R / (P + R) if P + R else 0
    print(f"Gold spans: {gold_total}   Predicted spans: {pred_total}")
    print(f"STRICT  P={P:.3f} R={R:.3f} F1={F:.3f}")
    print(f"LENIENT recall (any overlap) = {ltp / gold_total:.3f}")
    print("Baseline was: STRICT P=0.535 R=0.166 F1=0.254, LENIENT recall=0.207")

if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("build", "all"):
        build()
    if step in ("train", "all"):
        train()
    if step in ("eval", "all"):
        evaluate()