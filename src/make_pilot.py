import os
import random
import pandas as pd

D = os.environ.get("EVAL_DIR", "data/eval")
OUT = f"{D}/pilot"
SEED = 2026            # fixed, so the same pairs are drawn every time
N_POST, N_RES = 5, 6   # 5 postings x 6 resumes = 30 pairs

posts = pd.read_csv(f"{D}/postings.csv")
res = pd.read_csv(f"{D}/resumes.csv")      # approved resumes only (made by build_eval_set.py)
if len(posts) < N_POST or len(res) < N_RES:
    raise SystemExit(f"Need at least {N_POST} postings and {N_RES} approved resumes. "
                     f"You have {len(posts)} postings and {len(res)} approved resumes.")
os.makedirs(OUT, exist_ok=True)
if os.path.exists(f"{OUT}/labels_pilot_a.csv") or os.path.exists(f"{OUT}/labels_pilot_b.csv"):
    raise SystemExit("Pilot sheets already exist and may contain labels. Not overwritten. "
                     "For a second pilot round, move the old pilot folder first.")

rng = random.Random(SEED)
pp = rng.sample(sorted(posts.posting_id), N_POST)
rr = rng.sample(sorted(res.resume_id), N_RES)
pairs = [(p, r) for p in pp for r in rr]
rng.shuffle(pairs)                          # postings and resumes are mixed up

ptext = dict(zip(posts.posting_id, posts.text))
rtext = dict(zip(res.resume_id, res.text))

sheet = pd.DataFrame([(i, p, r, "") for i, (p, r) in enumerate(pairs, 1)],
                     columns=["pair_no", "posting_id", "resume_id", "label"])
sheet.to_csv(f"{OUT}/labels_pilot_a.csv", index=False)
sheet.to_csv(f"{OUT}/labels_pilot_b.csv", index=False)

RUBRIC = """LABELS (from the protocol, section 4)
 2 = clear shortlist: the core skill is shown in real work AND at least 60% of the required skills are shown in real work.
 1 = partial fit: not a 2, and at least one of: the core skill is shown; at least 2 required skills are shown;
     a closely related technology to the core skill is shown in real work; or at least 60% of required skills are only listed.
 0 = not a fit: none of the conditions for 1 holds.
 'Shown' = used in a project, job or internship in the CV. 'Listed' = only named in a list or course.
 If unsure between two labels, pick the lower one.
 Work ALONE. Do not discuss pairs. Do not look at any system score. Ignore name, gender, school, photo, CV design.
"""
with open(f"{OUT}/pilot_packet.txt", "w", encoding="utf-8") as f:
    f.write(RUBRIC + "\n")
    for i, (p, r) in enumerate(pairs, 1):
        f.write("=" * 78 + f"\nPAIR {i}   (posting {p}, resume {r})\n" + "=" * 78 + "\n")
        f.write("--- POSTING ---\n" + ptext[p].strip() + "\n\n--- RESUME ---\n" + rtext[r].strip() + "\n\n")

req = pd.DataFrame([(p, "", "") for p in pp for _ in range(6)], columns=["posting_id", "required_skill", "is_core"])
req.to_csv(f"{OUT}/required_skills_TEMPLATE.csv", index=False)

print(f"Pilot written to {OUT}")
print(f"  {len(pairs)} pairs from postings {sorted(pp)} and resumes {sorted(rr)}")
print("  labels_pilot_a.csv and labels_pilot_b.csv: one copy for each labeller (blank labels)")
print("  pilot_packet.txt: the texts to read. PRIVATE, never share it outside the two labellers")
print("  required_skills_TEMPLATE.csv: the two labellers agree 3 to 8 required skills per posting and mark one as core")