import random
from pathlib import Path

OUT = Path("data/eval_fake")
OUT.mkdir(parents=True, exist_ok=True)
rng = random.Random(7)

TYPES = {
    "backend": ["Python", "Django", "SQL", "REST APIs", "Git", "PostgreSQL", "Docker"],
    "web": ["JavaScript", "React", "HTML", "CSS", "Node.js", "Git", "REST APIs"],
    "data": ["Python", "pandas", "machine learning", "SQL", "TensorFlow", "statistics", "Git"],
    "mobile": ["Kotlin", "Android", "Flutter", "Git", "REST APIs", "Firebase", "Java"],
    "qa": ["Selenium", "test automation", "Python", "SQL", "Git", "JUnit", "Jira"],
    "devops": ["Docker", "Kubernetes", "AWS", "Linux", "CI/CD", "Git", "Terraform"],
}
kinds = list(TYPES)

def text(kind, n_extra=0):
    s = TYPES[kind][:]
    rng.shuffle(s)
    other = rng.choice([k for k in kinds if k != kind])
    s = s[:6] + rng.sample(TYPES[other], n_extra)
    return ", ".join(s)

postings, resumes, labels = [], [], []
for i in range(20):
    kind = kinds[i % len(kinds)]
    pid = f"P{i+1:02d}"
    body = ("Software Engineering Intern. We are looking for a motivated student to join our team. "
            "Requirements: strong knowledge of " + text(kind) + ". Good communication skills.")
    postings.append((pid, kind, body))

for j in range(20):
    kind = kinds[j % len(kinds)]
    rid = f"R{j+1:02d}"
    body = ("Final-year computer science student. Skills: " + text(kind, n_extra=2) +
            ". Completed several university projects.")
    resumes.append((rid, kind, body))

for pid, pk, _ in postings:
    for rid, rk, _ in resumes:
        if pk == rk:
            lab = 2
        elif {pk, rk} in ({"backend", "data"}, {"backend", "web"}, {"web", "mobile"},
                          {"devops", "backend"}, {"qa", "backend"}):
            lab = 1
        else:
            lab = 0
        labels.append((pid, rid, lab))

import csv
def w(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        c = csv.writer(f); c.writerow(header); c.writerows(rows)

w("postings.csv", ["posting_id", "text"], [(p, t) for p, _, t in postings])
w("resumes.csv", ["resume_id", "text"], [(r, t) for r, _, t in resumes])
w("labels_final.csv", ["posting_id", "resume_id", "label"], labels)
print("Fake data written to", OUT, "|", len(postings), "postings,", len(resumes), "resumes,", len(labels), "pairs")
