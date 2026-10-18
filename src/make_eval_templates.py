import os
import pandas as pd

os.makedirs("data/eval", exist_ok=True)

postings = pd.DataFrame([
    ("P1", "Backend Intern", "Build REST APIs using Python and FastAPI. Work with SQL databases, Git and Docker."),
    ("P2", "Data Intern", "Analyse data with Python, pandas and SQL. Build machine learning models with scikit-learn."),
], columns=["posting_id", "title", "text"])

resumes = pd.DataFrame([
    ("R1", "CS student. Skills: Python, FastAPI, MySQL, Git, Docker. Built a REST API project."),
    ("R2", "CS student. Skills: React, JavaScript, HTML, CSS, Node.js."),
    ("R3", "CS student. Skills: Python, pandas, SQL, scikit-learn, TensorFlow."),
    ("R4", "CS student. Skills: Java, C++, Git."),
], columns=["resume_id", "text"])

labels = pd.DataFrame([
    ("P1", "R1", 2), ("P1", "R2", 0), ("P1", "R3", 1), ("P1", "R4", 0),
    ("P2", "R1", 1), ("P2", "R2", 0), ("P2", "R3", 2), ("P2", "R4", 0),
], columns=["posting_id", "resume_id", "label"])

postings.to_csv("data/eval/postings.csv", index=False)
resumes.to_csv("data/eval/resumes.csv", index=False)
for f in ("labels_a", "labels_b", "labels_final"):
    labels.to_csv(f"data/eval/{f}.csv", index=False)
print("Demo templates written to data/eval/ (replace with real data)")