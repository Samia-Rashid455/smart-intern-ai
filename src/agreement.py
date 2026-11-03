import pandas as pd
from sklearn.metrics import cohen_kappa_score

D = "data/eval"
THRESHOLD = 0.6   # fixed in the protocol, do not change after labelling starts

a = pd.read_csv(f"{D}/labels_a.csv")
b = pd.read_csv(f"{D}/labels_b.csv")

for name, df in (("labels_a", a), ("labels_b", b)):
    blank = int(df["label"].isna().sum())
    if blank:
        raise SystemExit(f"{name}.csv has {blank} blank labels. Every pair needs 2, 1 or 0.")
    bad = df[~df["label"].isin([0, 1, 2])]
    if len(bad):
        raise SystemExit(f"{name}.csv has labels that are not 0, 1 or 2:\n{bad.head()}")

m = a.merge(b, on=["posting_id", "resume_id"], suffixes=("_a", "_b"), how="outer", indicator=True)
if (m["_merge"] != "both").any():
    raise SystemExit("The two sheets do not cover the same pairs. Check both files.")
m["label_a"] = m["label_a"].astype(int)
m["label_b"] = m["label_b"].astype(int)

raw = (m.label_a == m.label_b).mean()
k = cohen_kappa_score(m.label_a, m.label_b)
kw = cohen_kappa_score(m.label_a, m.label_b, weights="quadratic")

print(f"Pairs labelled by both: {len(m)}")
print(f"Raw agreement:               {raw:.3f}")
print(f"Cohen's kappa:               {k:.3f}")
print(f"Weighted kappa (quadratic):  {kw:.3f}   <- the one used by the rule")
print("\nHow often each labeller used each label:")
print(pd.DataFrame({"A": m.label_a.value_counts(), "B": m.label_b.value_counts()}).fillna(0).astype(int).sort_index().to_string())
print("\nA (rows) against B (columns):")
print(pd.crosstab(m.label_a, m.label_b).to_string())

d = m[m.label_a != m.label_b][["posting_id", "resume_id", "label_a", "label_b"]]
d.to_csv(f"{D}/disagreements.csv", index=False)
print(f"\n{len(d)} disagreements saved to {D}/disagreements.csv")

if kw >= THRESHOLD:
    print(f"\nRESULT: weighted kappa {kw:.2f} is at least {THRESHOLD}. The labels are usable.")
    print("Next: settle each disagreement by discussion (a third person decides if needed),")
    print("then write labels_final.csv. Do not edit labels_a.csv or labels_b.csv.")
else:
    print(f"\nRESULT: weighted kappa {kw:.2f} is below {THRESHOLD}. The labels are NOT usable yet.")
    print("Stop. Fix the rubric with your supervisor and relabel. Do not compute any system result.")