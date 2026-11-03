import glob
import os
import re
import pandas as pd

D = "data/eval"
RES_DIR = f"{D}/resumes_txt"
POST_DIR = f"{D}/postings_txt"
REVIEW = f"{D}/privacy_review.csv"
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(POST_DIR, exist_ok=True)

# --- what the scan looks for -------------------------------------------------
HARD = {   # contact details: a resume with these can never be approved
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "phone": re.compile(r"\+?\d[\d\s\-()]{8,}\d"),
    "link": re.compile(r"https?://|www\.|linkedin\.com|github\.com", re.I),
    "id number": re.compile(r"\b\d{5}-\d{7}-\d\b"),
    "social handle": re.compile(r"(?<!\w)@\w{3,}"),
}
SOFT = {   # possible identifying details: a person must read and decide
    "possible name": re.compile(r"\b(?:mr|ms|mrs|miss|dr)\.?\s+[A-Z][a-z]+", re.I),
    "personal detail": re.compile(r"\b(date of birth|dob|born|father|husband|marital|nationality|religion)\b", re.I),
    "organisation": re.compile(r"\b(pvt|ltd|llc|inc|sdn bhd|technologies|solutions|systems|software house|bank)\b", re.I),
    "school": re.compile(r"\b(university|college|institute|school|fast|nust|comsats|giki|bahria|iqra)\b", re.I),
    "place": re.compile(r"\b(islamabad|lahore|karachi|rawalpindi|peshawar|quetta|multan|faisalabad|bahawalpur|pakistan|street|road|sector)\b", re.I),
}

def first_line_name(text):
    line = next((l.strip() for l in text.splitlines() if l.strip()), "")
    words = line.split()
    if 2 <= len(words) <= 4 and len(line) < 40 and not any(ch.isdigit() for ch in line) \
            and all(w[:1].isupper() for w in words):
        return line
    return None

def scan(text):
    hard = [n for n, rx in HARD.items() if rx.search(text)]
    soft = [n for n, rx in SOFT.items() if rx.search(text)]
    if first_line_name(text):
        soft.append("first line looks like a name")
    return hard, soft

def read_all(folder, prefix):
    rows = []
    for path in sorted(glob.glob(f"{folder}/{prefix}*.txt")):
        pid = os.path.splitext(os.path.basename(path))[0].upper()
        rows.append((pid, open(path, encoding="utf-8", errors="ignore").read().strip()))
    return rows

resumes = read_all(RES_DIR, "R")
postings = read_all(POST_DIR, "P")
print(f"Found {len(resumes)} resumes and {len(postings)} postings")
if not resumes or not postings:
    raise SystemExit("Put R01.txt... in data/eval/resumes_txt and P01.txt... in data/eval/postings_txt, then run again.")

# --- privacy review sheet (keeps what a person already typed) ----------------
old = {}
if os.path.exists(REVIEW):
    prev = pd.read_csv(REVIEW, dtype=str).fillna("")
    old = {r.resume_id: (r.status.strip().lower(), r.reviewer.strip()) for r in prev.itertuples()}

review_rows, approved, blocked, waiting = [], [], [], []
for rid, text in resumes:
    hard, soft = scan(text)
    status, reviewer = old.get(rid, ("", ""))
    if hard:
        blocked.append((rid, hard))
    elif status == "approved" and reviewer:
        approved.append((rid, text))
    else:
        waiting.append(rid)
    review_rows.append((rid, "; ".join(hard + soft), status, reviewer))
pd.DataFrame(review_rows, columns=["resume_id", "flags", "status", "reviewer"]).to_csv(REVIEW, index=False)

print("\nPRIVACY: this scan CANNOT prove a resume is anonymous. It only flags likely problems.")
for rid, hard in blocked:
    print(f"  BLOCKED {rid}: contains {', '.join(hard)}. Remove it from the .txt file, then run again.")
if waiting:
    print(f"  {len(waiting)} resumes still need a person to read them completely: {', '.join(waiting)}")
    print(f"  Open {REVIEW}, read each resume, fix the .txt if needed, then type 'approved' in status and your name in reviewer.")
print(f"  Approved: {len(approved)} of {len(resumes)}")

if not approved:
    raise SystemExit("\nNo approved resumes yet, so no evaluation files were written.")

# --- evaluation files from approved resumes only ------------------------------
def first_line(t):
    return next((l.strip() for l in t.splitlines() if l.strip()), "")[:80]

pd.DataFrame([(p, first_line(t), t) for p, t in postings],
             columns=["posting_id", "title", "text"]).to_csv(f"{D}/postings.csv", index=False)
pd.DataFrame(approved, columns=["resume_id", "text"]).to_csv(f"{D}/resumes.csv", index=False)

pairs = pd.DataFrame([(p, r, "") for p, _ in postings for r, _ in approved],
                     columns=["posting_id", "resume_id", "label"])
for name in ("labels_a", "labels_b"):
    path = f"{D}/{name}.csv"
    if os.path.exists(path):
        have = pd.read_csv(path, dtype=str)
        missing = pairs.merge(have[["posting_id", "resume_id"]], how="left",
                              on=["posting_id", "resume_id"], indicator=True)
        missing = missing[missing["_merge"] == "left_only"].drop(columns="_merge")
        print(f"{path} exists, not overwritten" + (f" ({len(missing)} new pairs are NOT in it)" if len(missing) else ""))
    else:
        pairs.to_csv(path, index=False)
        print(f"Created blank {path} with {len(pairs)} pairs")
print("\nLabel scale: 2 = good fit, 1 = partial fit, 0 = not a fit.")