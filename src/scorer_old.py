import numpy as np
from normalisation import Normaliser, _clean
# A student skill on the left also counts as the skill on the right.
# One direction only: mysql covers a job needing sql, but sql does not cover a job needing mysql.
IMPLIES = {
    "mysql": ["sql"], "postgresql": ["sql"], "sqlite": ["sql"],
    "microsoft sql server": ["sql"], "oracle database": ["sql"],
    "tensorflow": ["machine learning"], "pytorch": ["machine learning"],
    "scikit-learn": ["machine learning"],
    "react": ["javascript"], "node.js": ["javascript"], "typescript": ["javascript"],
        "git": ["version control software", "version control"],
    "github": ["git", "version control software", "version control"],
    "deep learning": ["machine learning"],
}
# Tool or specific skill on the left also counts as the concept on the right.
# One direction only. These are judgment calls: review them with a teammate.
for _k, _v in {
    "rest api": ["api integration", "web services"],
    "node.js": ["backend development"],
    "express": ["backend development"],
    "django": ["backend development"],
    "mysql": ["database integration"],
    "mongodb": ["database integration"],
    "sql": ["database integration"],
    "python": ["software development"],
    "java": ["software development"],
    "javascript": ["software development"],
    "react": ["software development"],
}.items():
    IMPLIES[_k] = list(dict.fromkeys(IMPLIES.get(_k, []) + _v))
class Scorer:
    def __init__(self, normaliser=None, threshold=0.85):
        self.n = normaliser or Normaliser()
        self.threshold = threshold      # tune on hand-checked pairs, then freeze

    def score(self, job_skills, student_skills, preferred_skills=None):
        """
        job_skills: required skills (weight 1)
        preferred_skills: optional skills (weight 0.5)
        student_skills: skills of the student
        Inputs should already be normalised; they are lower-cased here.
        """
        required = list(dict.fromkeys(_clean(s) for s in job_skills))
        preferred = [s for s in dict.fromkeys(_clean(s) for s in (preferred_skills or []))
                     if s not in required]
        student = list(dict.fromkeys(_clean(s) for s in student_skills))
        student = list(dict.fromkeys(_clean(s) for s in student_skills))
        student = list(dict.fromkeys(student + [p for s in student for p in IMPLIES.get(s, [])]))
        weights = {s: 1.0 for s in required}
        weights.update({s: 0.5 for s in preferred})
        job = list(weights)

        if not job:
            return {"match_pct": 0.0, "matched": [], "gap": []}
        if not student:
            return {"match_pct": 0.0, "matched": [], "gap": required}

        # exact matches first, embeddings only for the rest
        covered = {s for s in job if s in set(student)}
        rest = [s for s in job if s not in covered]
        if rest:
            sims = self.n.embed(rest) @ self.n.embed(student).T
            for k, s in enumerate(rest):
                if sims[k].max() >= self.threshold:
                    covered.add(s)

        total = sum(weights.values())
        got = sum(weights[s] for s in covered)
        return {
            "match_pct": round(100 * got / total, 1),
            "matched": [s for s in job if s in covered],
            "gap": [s for s in required if s not in covered],   # gap shows required only
        }

if __name__ == "__main__":
    sc = Scorer()
    job = ["python", "sql", "git", "docker", "rest api"]
    student = ["python", "mysql", "git", "machine learning"]
    print(sc.score(job, student))
    print(sc.score(job, student, preferred_skills=["kubernetes"]))
    print(sc.score(job, []))