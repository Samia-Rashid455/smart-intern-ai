import re
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

MASTER = "data/processed/master_skills.csv"
VECTORS = "models/skill_vectors.npy"

ALIASES = {
    # same skill, one name
    "agile": "agile", "agile development": "agile", "agile methodologies": "agile",
    "agile environment": "agile",
    "object-oriented programming": "object-oriented programming",
    "object oriented programming": "object-oriented programming",
    "oop": "object-oriented programming",
    "problem solving": "problem solving", "problem-solving": "problem solving",
    "communication skills": "communication",
    "back-end web development": "backend development",
    "back-end development": "backend development",
    "backend development": "backend development",
    "code review": "code review", "code reviews": "code review",
    "reviewing code": "code review",
    # keep these exactly as written (ESCO would rename them)
    "debugging": "debugging", "troubleshooting": "troubleshooting",
    "software development": "software development", "web services": "web services",
    "unit testing": "unit testing",
    # abbreviations and variants
    "ml": "machine learning", "dl": "deep learning", "nlp": "natural language processing",
    "ai": "artificial intelligence", "js": "javascript", "ts": "typescript",
    "k8s": "kubernetes", "postgres": "postgresql", "sklearn": "scikit-learn",
    "node": "node.js", "nodejs": "node.js", "reactjs": "react", "react.js": "react",
    "rest": "rest api", "restful api": "rest api", "restful apis": "rest api",
    "rest apis": "rest api", "ci/cd": "continuous integration",
    "sql databases": "sql", "relational databases": "sql",
    "mysql database": "mysql", "python programming": "python",
    "c plus plus": "c++", "cpp": "c++", "amazon web services": "aws",
    "data modeling": "data modelling",
}
ALIASES.update({
    "time management": "time management",
    "web development": "web development",
    "jira": "jira",
    "communication": "communication",
    "unit tests": "unit testing",
    "express.js": "express",
    "html5": "html",
})
# Vague ESCO activity phrases: kept for exact matching, skipped in embedding search
VAGUE_PREFIXES = ("use ", "apply ", "perform ", "manage ", "conduct ",
                  "provide ", "ensure ", "execute ", "operate ", "monitor ")

def _clean(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()

class Normaliser:
    def __init__(self, threshold=0.75, tie_margin=0.03):
        self.threshold = threshold
        self.tie_margin = tie_margin
        self.skills = pd.read_csv(MASTER)["skill"].dropna().astype(str).tolist()
        self.vecs = np.load(VECTORS)
        assert len(self.skills) == len(self.vecs), "Re-run embed_skills.py: master list changed"
        self.index = {s: i for i, s in enumerate(self.skills)}
        self.allowed = np.array([not s.startswith(VAGUE_PREFIXES) for s in self.skills])
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

    def embed(self, phrases):
        return self.model.encode(phrases, normalize_embeddings=True, batch_size=64)

    def map_many(self, phrases):
        """Return (original, mapped, similarity, how) for each phrase."""
        phrases = [_clean(p) for p in phrases]
        out = [None] * len(phrases)
        todo = []
        for i, p in enumerate(phrases):
            if p in ALIASES:                      # aliases always win
                out[i] = (p, ALIASES[p], 1.0, "alias")
            elif p in self.index:
                out[i] = (p, p, 1.0, "exact")
            else:
                todo.append(i)
        if todo:
            q = self.embed([phrases[i] for i in todo])
            sims = q @ self.vecs.T
            sims[:, ~self.allowed] = -1.0
            for row, i in enumerate(todo):
                r = sims[row]
                best = float(r.max())
                if best >= self.threshold:
                    cand = np.where(r >= best - self.tie_margin)[0]
                    j = min(cand, key=lambda k: len(self.skills[k]))
                    out[i] = (phrases[i], self.skills[j], float(r[j]), "embed")
                else:
                    out[i] = (phrases[i], phrases[i], best, "kept")
        return out

    def normalise(self, skills):
        seen, result = set(), []
        for _, mapped, _, _ in self.map_many(skills):
            if mapped not in seen:
                seen.add(mapped)
                result.append(mapped)
        return result

if __name__ == "__main__":
    n = Normaliser()
    tests = ["ML", "Python programming", "REST APIs", "SQL databases", "version control",
             "building scalable web services", "problem solving", "Tensorflow", "ReactJS"]
    for orig, mapped, sim, how in n.map_many(tests):
        print(f"{orig!r:36} -> {mapped!r:36} {sim:.2f} {how}")
# --- additions from the tuning postings ---
ALIASES.update({
    "restful api": "rest api",
    "restful api development": "rest api",
    "restful web services": "rest api",
    "software engineering": "software engineering",
})
