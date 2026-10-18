import numpy as np
import pandas as pd
from normalisation import Normaliser

pairs = pd.read_csv("data/eval/skill_pairs.csv")
n = Normaliser()

a = n.embed(pairs["skill_a"].str.lower().tolist())
b = n.embed(pairs["skill_b"].str.lower().tolist())
pairs["sim"] = (a * b).sum(axis=1)       # cosine (vectors are normalised)
y = pairs["same"].values

print(pairs.sort_values("sim", ascending=False)[["skill_a", "skill_b", "same", "sim"]]
      .to_string(index=False, float_format=lambda x: f"{x:.2f}"))

print(f"\n{'thr':>5} {'P':>6} {'R':>6} {'F1':>6}  (pairs: {len(pairs)}, positives: {int(y.sum())})")
best = None
for t in np.arange(0.50, 0.96, 0.05):
    pred = (pairs["sim"].values >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    P = tp / (tp + fp) if tp + fp else 0
    R = tp / (tp + fn) if tp + fn else 0
    F = 2 * P * R / (P + R) if P + R else 0
    print(f"{t:5.2f} {P:6.2f} {R:6.2f} {F:6.2f}")
    if best is None or F > best[1]:
        best = (round(float(t), 2), F)
print(f"\nBest F1 at threshold {best[0]} (F1 {best[1]:.2f})")