import re
import pandas as pd
from datasets import load_dataset
from normalisation import Normaliser

ESCO_FULL = "data/raw/esco_skills.csv"
NOT_PRESENT = "label not present"

def clean(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()

# Map every ESCO label (preferred or alternative) to one canonical name, so that
# mapping to a synonym of the gold skill still counts as correct.
esco = pd.read_csv(ESCO_FULL, encoding="utf-8")
canon = {}
for _, r in esco.iterrows():
    p = clean(r["preferredLabel"])
    canon[p] = p
    if pd.notna(r.get("altLabels")):
        for a in re.split(r"[\n|;]", str(r["altLabels"])):
            if a.strip():
                canon.setdefault(clean(a), p)

def c(s):
    return canon.get(s, s)

n = Normaliser()
ds = load_dataset("TechWolf/skill-extraction-tech")

def evaluate(split, threshold, show_errors=0):
    n.threshold = threshold
    df = ds[split].to_pandas()
    df["span"] = df["span"].fillna("").astype(str)
    res = n.map_many(df["span"].tolist())
    df["mapped"] = [m for _, m, _, _ in res]
    df["how"] = [h for _, _, _, h in res]
    df["gold"] = df["label"].map(clean)

    pos = df[df["gold"] != NOT_PRESENT]
    neg = df[df["gold"] == NOT_PRESENT]
    in_master = pos["gold"].map(lambda g: g in n.index or c(g) in {c(s) for s in n.index})
    correct = pos.apply(lambda r: c(r["mapped"]) == c(r["gold"]), axis=1)

    out = {
        "thr": threshold,
        "rows_with_esco_label": len(pos),
        "gold_in_our_list": round(in_master.mean(), 3),
        "accuracy_all": round(correct.mean(), 3),
        "accuracy_when_gold_in_list": round(correct[in_master].mean(), 3),
        "not_present_rows": len(neg),
        "not_present_wrongly_mapped_by_embedding": round((neg["how"] == "embed").mean(), 3),
    }
    if show_errors:
        bad = pos[~correct & in_master][["span", "mapped", "label", "how"]]
        print(f"\n{show_errors} example errors where the gold skill IS in our list:")
        print(bad.head(show_errors).to_string(index=False))
    return out

print("=== Threshold sweep on VALIDATION ===")
rows = [evaluate("validation", t) for t in (0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90)]
print(pd.DataFrame(rows).to_string(index=False))

best = max(rows, key=lambda r: r["accuracy_when_gold_in_list"] - r["not_present_wrongly_mapped_by_embedding"])
print("\nChosen threshold (validation):", best["thr"])

print("\n=== FINAL on TEST (run once) ===")
print(pd.DataFrame([evaluate("test", best["thr"], show_errors=25)]).T)