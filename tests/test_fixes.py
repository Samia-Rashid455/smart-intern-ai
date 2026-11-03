import numpy as np
import pytest
from cleaning import clean_phrase
from scorer import Scorer, expand, merge_rules


class NoMatch:                       # embeddings never match: tests exact + implication logic only
    def embed(self, ps):
        return np.zeros((len(ps), 8))


class Similar:                       # pretends every phrase is identical to every other (to test `via`)
    def embed(self, ps):
        return np.ones((len(ps), 8)) / np.sqrt(8)


# ---------- clean_phrase ----------
@pytest.mark.parametrize("raw,expected", [
    ("C", "c"), ("R", "r"), ("Go", "go"),
    ("support vector machines", "support vector machines"),
    ("test driven development", "test driven development"),
    ("test automation", "test automation"),
    ("design patterns", "design patterns"), ("design systems", "design systems"),
    ("build tools", "build tools"), ("team management", "team management"),
    ("Using Python", "python"), ("experience with docker", "docker"),
    ("node.js", "node.js"), ("ci/cd", "ci/cd"),
    ("2023", None), ("05/2022", None), ("the", None),
    ("3 years of experience", None), ("experience", None), ("team", None),
    ("internship", None), ("maintain servers", None), ("use ", None),
])
def test_clean_phrase(raw, expected):
    assert clean_phrase(raw) == expected


def test_known_master_skill_is_protected():
    assert clean_phrase("test case design", known={"test case design"}) == "test case design"


# ---------- scorer ----------
JOB = ["sql", "database integration"]

@pytest.mark.parametrize("db", ["mysql", "postgresql", "sqlite", "microsoft sql server"])
def test_all_databases_get_equal_coverage(db):
    r = Scorer(NoMatch()).score(JOB, [db])
    assert r["match_pct"] == 100.0 and r["status"] == "ok"

def test_implication_is_one_direction():
    r = Scorer(NoMatch()).score(["mysql"], ["sql"])
    assert r["match_pct"] == 0.0 and r["gap"] == ["mysql"]

def test_transitive_chain():
    assert "version control" in expand(["github"], merge_rules())

def test_rules_can_be_switched_off():
    on = Scorer(NoMatch()).score(["software development"], ["python"])["match_pct"]
    off = Scorer(NoMatch(), use_concept_rules=False).score(["software development"], ["python"])["match_pct"]
    assert on == 100.0 and off == 0.0

def test_status_distinguishes_no_data_from_zero():
    s = Scorer(NoMatch())
    assert s.score([], ["python"])["status"] == "no_job_skills"
    assert s.score(["python"], [])["status"] == "no_student_skills"
    assert s.score(["python"], ["java"])["status"] == "ok"

def test_via_explains_matches():
    r = Scorer(NoMatch()).score(["python", "software development"], ["python"])
    assert r["via"]["python"] == "exact"
    assert r["via"]["software development"] == "implied by python"
    r2 = Scorer(Similar(), threshold=0.5).score(["fastapi"], ["python"])
    assert r2["via"]["fastapi"].startswith("similar to")

def test_preferred_weighs_half_and_gap_lists_required_only():
    r = Scorer(NoMatch()).score(["python"], ["python"], preferred_skills=["docker"])
    assert r["match_pct"] == round(100 * 1.0 / 1.5, 1) and r["gap"] == []
