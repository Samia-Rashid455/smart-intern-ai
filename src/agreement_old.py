import pandas as pd
from sklearn.metrics import cohen_kappa_score

a = pd.read_csv("data/eval/labels_a.csv")
b = pd.read_csv("data/eval/labels_b.csv")
m = a.merge(b, on=["posting_id", "resume_id"], suffixes=("_a", "_b"))

print("Pairs labelled by both:", len(m))
print(f"Raw agreement:          {(m.label_a == m.label_b).mean():.3f}")
print(f"Cohen's kappa:          {cohen_kappa_score(m.label_a, m.label_b):.3f}")
print(f"Weighted kappa (quad.): {cohen_kappa_score(m.label_a, m.label_b, weights='quadratic'):.3f}")

d = m[m.label_a != m.label_b]
d.to_csv("data/eval/disagreements.csv", index=False)
print(f"{len(d)} disagreements saved to data/eval/disagreements.csv (discuss, then write labels_final.csv)")