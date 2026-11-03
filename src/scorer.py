"""Fixed scorer (drop-in for scorer.py; return dict only gains keys, so the frozen interface still works).

What changed (see review document, items 24-30):
  * implications are applied transitively (PostgreSQL -> SQL -> database integration), so coverage no longer
    depends on which tool name a student wrote
  * tool rules and concept rules are separate and can be switched off for the planned ablation
  * the result says WHY a skill matched (`via`) and carries a `status`, so "no data" is not shown as 0%
  * the threshold is an explicit argument; set it from the re-tuning run, not from a default nobody checked
"""
import re
import numpy as np
SCORER_THRESHOLD = 0.70   # provisional: tuned on 44 skill pairs; re-tune on the labelled set, then freeze
# Tool -> language / category. Defensible, one direction only.
TOOL_RULES = {
    "mysql": ["sql"], "postgresql": ["sql"], "sqlite": ["sql"],
    "microsoft sql server": ["sql"], "oracle database": ["sql"],
    "tensorflow": ["machine learning"], "pytorch": ["machine learning"],
    "scikit-learn": ["machine learning"], "deep learning": ["machine learning"],
    "react": ["javascript"], "node.js": ["javascript"], "typescript": ["javascript"],
    "git": ["version control", "version control software"], "github": ["git"],
}
# Tool / skill -> broad concept. Judgment calls: review with a teammate, test on the labelled set, then freeze.
CONCEPT_RULES = {
    "rest api": ["api integration", "web services"],
    "node.js": ["backend development"], "express": ["backend development"],
    "django": ["backend development"],
    "sql": ["database integration"], "mongodb": ["database integration"],
    "python": ["software development"], "java": ["software development"],
    "javascript": ["software development"], "react": ["software development"],
}


def _clean(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def _dedup(items):
    return list(dict.fromkeys(_clean(s) for s in items))


def merge_rules(use_tool_rules=True, use_concept_rules=True):
    rules = {}
    for on, table in ((use_tool_rules, TOOL_RULES), (use_concept_rules, CONCEPT_RULES)):
        if on:
            for k, v in table.items():
                rules[k] = list(dict.fromkeys(rules.get(k, []) + v))
    return rules


def expand(skills, rules):
    """Transitive closure. Returns {skill: origin}, origin None for skills the student wrote."""
    origin = {s: None for s in skills}
    queue = list(skills)
    while queue:
        s = queue.pop(0)
        for p in rules.get(s, []):
            if p not in origin:
                origin[p] = origin[s] or s
                queue.append(p)
    return origin


class Scorer:
    def __init__(self, normaliser=None, threshold=SCORER_THRESHOLD,
                 use_tool_rules=True, use_concept_rules=True):
        if normaliser is None:
            from normalisation import Normaliser
            normaliser = Normaliser()
        self.n = normaliser
        self.threshold = threshold
        self.rules = merge_rules(use_tool_rules, use_concept_rules)

    def score(self, job_skills, student_skills, preferred_skills=None):
        required = _dedup(job_skills)
        preferred = [s for s in _dedup(preferred_skills or []) if s not in required]
        student = _dedup(student_skills)
        base = {"match_pct": 0.0, "matched": [], "gap": [], "via": {}, "status": "ok",
                "n_job_skills": len(required) + len(preferred), "n_student_skills": len(student)}
        if not required and not preferred:
            return {**base, "status": "no_job_skills"}
        if not student:
            return {**base, "gap": required, "status": "no_student_skills"}

        weights = {s: 1.0 for s in required}
        weights.update({s: 0.5 for s in preferred})
        job = list(weights)
        origin = expand(student, self.rules)
        pool = list(origin)

        covered, via = set(), {}
        for s in job:
            if s in origin:
                covered.add(s)
                via[s] = "exact" if origin[s] is None else f"implied by {origin[s]}"
        rest = [s for s in job if s not in covered]
        if rest:
            sims = self.n.embed(rest) @ self.n.embed(pool).T
            for k, s in enumerate(rest):
                j = int(sims[k].argmax())
                if sims[k][j] >= self.threshold:
                    covered.add(s)
                    via[s] = f"similar to {pool[j]}"

        got = sum(weights[s] for s in covered)
        return {**base,
                "match_pct": round(100 * got / sum(weights.values()), 1),
                "matched": [s for s in job if s in covered],
                "gap": [s for s in required if s not in covered],
                "via": via}
