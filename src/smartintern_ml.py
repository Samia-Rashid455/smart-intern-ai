import pandas as pd
import spacy
from spacy.matcher import PhraseMatcher
from spacy.util import filter_spans

from normalisation import Normaliser, VAGUE_PREFIXES, ALIASES
from scorer import Scorer
from cleaning import clean_phrase, BLOCK_PHRASES

MASTER = "data/processed/master_skills.csv"
NER_MODEL = "models/ner/model-best"

_nlp = _matcher = _norm = _scorer = None
_known = frozenset()

EXTRA_SKILLS = ["object-oriented programming", "object oriented programming", "oop",
                "back-end web development", "backend development", "back-end development",
                "problem solving", "problem-solving", "code review", "code reviews",
                "reviewing code", "unit testing", "unit tests", "teamwork", "time management",
                "leadership", "communication", "html", "html5", "express", "express.js",
                "rest apis", "restful apis", "data structures", "vs code",
                "full stack development"]


def load():
    """Call once at server start."""
    global _nlp, _matcher, _norm, _scorer, _known
    if _nlp is not None:
        return
    _nlp = spacy.load(NER_MODEL)
    skills = pd.read_csv(MASTER)["skill"].dropna().astype(str).tolist()
    skills = [s for s in skills if len(s) > 1 and not s.startswith(VAGUE_PREFIXES)]
    skills += EXTRA_SKILLS
    # protected skill names; blocked phrases must stay blocked even if they are in the list
    _known = frozenset(s for s in skills if s not in BLOCK_PHRASES)
    _matcher = PhraseMatcher(_nlp.vocab, attr="LOWER")
    _matcher.add("SKILL", list(_nlp.tokenizer.pipe(skills)))
    # short language names must map to themselves, not to a similar-looking skill
    ALIASES.update({"c": "c", "r": "r", "go": "go", "golang": "go"})
    _norm = Normaliser()
    _scorer = Scorer(_norm)


def extract_skills(text, use_matcher=True):
    """Return a de-duplicated list of raw skill phrases found in the text."""
    load()
    doc = _nlp(text)
    spans = list(doc.ents)
    if use_matcher:
        spans += [doc[s:e] for _, s, e in _matcher(doc)]
    spans = filter_spans(spans)          # on overlap, the longer span wins
    seen, out = set(), []
    for sp in spans:
        t = clean_phrase(sp.text, known=_known)
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def normalise(skills):
    load()
    return _norm.normalise(skills)


SOFT_SKILLS = {
    "communication", "teamwork", "team work", "problem solving", "problem-solving",
    "time management", "leadership", "collaboration", "adaptability", "creativity",
    "critical thinking", "work ethic", "attention to detail", "interpersonal skills",
    "organisation", "organization", "multitasking", "negotiation",
}


def _drop_soft(skills):
    return [s for s in (skills or []) if str(s).lower().strip() not in SOFT_SKILLS]


def score(job_skills, student_skills, preferred_skills=None):
    load()
    return _scorer.score(
        _drop_soft(job_skills),
        _drop_soft(student_skills),
        _drop_soft(preferred_skills) if preferred_skills is not None else None,
    )


if __name__ == "__main__":
    job = """We are looking for a Software Engineering Intern. You will build REST APIs
    using Python and FastAPI, work with SQL databases, and use Git and Docker.
    Experience with machine learning is a plus."""
    cv = """Final year CS student. Projects: web app with React and Node.js, MySQL database,
    trained a TensorFlow model for image classification. Skills: Python, Git, Java."""

    load()
    print("Scorer threshold:", _scorer.threshold)
    jr, cr = extract_skills(job), extract_skills(cv)
    print("JOB raw:", jr)
    print("CV raw: ", cr)
    j, c = normalise(jr), normalise(cr)
    print("JOB norm:", j)
    print("CV norm: ", c)
    print(score(j, c))