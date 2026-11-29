import sys, glob, os, csv
import smartintern_ml as m

folder = sys.argv[1] if len(sys.argv) > 1 else "data/eval/new_postings"
rows = []
for path in sorted(glob.glob(os.path.join(folder, "*.txt"))):
    text = open(path, encoding="utf-8").read()
    for raw in m.extract_skills(text):
        out = m.normalise([raw])
        rows.append([os.path.basename(path), raw, out[0] if out else "", "", ""])
os.makedirs("data/eval", exist_ok=True)
with open("data/eval/norm_labels.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["posting", "raw_phrase", "system_output", "correct_skill", "note"])
    w.writerows(rows)
print(len(rows), "rows written to data/eval/norm_labels.csv")