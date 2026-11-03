import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from normalisation import Normaliser

pairs = pd.read_csv("data/eval/skill_pairs.csv")
n = Normaliser()

a = n.embed(pairs["skill_a"].str.lower().tolist())
b = n.embed(pairs["skill_b"].str.lower().tolist())
pairs["sim"] = (a * b).sum(axis=1)

# 50/50 split, stratified so both halves have positives and negatives
tune, held = train_test_split(pairs, test_size=0.5, random_state=42, stratify=pairs["same"])

def prf(df, t):
    y = df["same"].values
    pred = (df["sim"].values >= t).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    P = tp / (tp + fp) if tp + fp else 0
    R = tp / (tp + fn) if tp + fn else 0
    F = 2 * P * R / (P + R) if P + R else 0
    return P, R, F, fp

print(f"Tune half: {len(tune)} pairs | Held-out half: {len(held)} pairs\n")
print("=== Sweep on TUNE half only ===")
print(f"{'thr':>5} {'P':>6} {'R':>6} {'F1':>6} {'false matches':>14}")
rows = []
for t in np.arange(0.50, 0.96, 0.05):
    P, R, F, fp = prf(tune, t)
    rows.append((round(float(t), 2), P, R, F, fp))
    print(f"{t:5.2f} {P:6.2f} {R:6.2f} {F:6.2f} {fp:14d}")

# Rule: among thresholds with zero false matches on the tune half, take the one with best recall.
# If none has zero false matches, fall back to best F1.
safe = [r for r in rows if r[4] == 0]
chosen = max(safe, key=lambda r: r[2])[0] if safe else max(rows, key=lambda r: r[3])[0]
print(f"\nChosen threshold (from tune half): {chosen}")

P, R, F, fp = prf(held, chosen)
print(f"\n=== Held-out half at {chosen} (report this) ===")
print(f"P={P:.2f}  R={R:.2f}  F1={F:.2f}  false matches={fp}")

print("\nHeld-out false matches (if any):")
bad = held[(held.sim >= chosen) & (held.same == 0)]
print(bad[["skill_a", "skill_b", "sim"]].to_string(index=False) if len(bad) else "none")