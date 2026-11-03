import re
import pandas as pd
import spacy
from spacy.matcher import PhraseMatcher
from spacy.util import filter_spans

from normalisation import Normaliser, VAGUE_PREFIXES
from scorer import Scorer

MASTER = "data/processed/master_skills.csv"
NER_MODEL = "models/ner/model-best"

_nlp = _matcher = _norm = _scorer = None

LEAD = ("build ", "building ", "develop ", "developing ", "use ", "using ",
        "work with ", "working with ", "experience with ", "knowledge of ",
        "familiarity with ", "proficiency in ", "design ", "implement ")
BAD_WORDS = {"student", "year", "years", "intern", "internship", "degree",
             "university", "experience", "team", "we", "you"}

BLOCK_PHRASES = {"practical skills", "computer science", "information technology"}

BLOCK_PHRASES = {"practical skills", "computer science", "information technology",
                 "software solutions", "legacy modernization", "programming languages",
                 "modern programming languages", "attention to detail"}

# Phrases starting with these verbs are tasks, not skills, so they are dropped
DROP_START = ("maintain ", "resolve ", "supporting ", "support ", "test ", "modernizing ",
              "assist ", "write ", "contribute ", "participate ", "help ", "ensure ")
EXTRA_SKILLS = ["object-oriented programming", "object oriented programming", "oop",
                "back-end web development", "backend development", "back-end development",
                "problem solving", "problem-solving", "code review", "code reviews",
                "unit testing", "teamwork", "time management","html", "html5", "express", "express.js", "rest apis", "restful apis",
"communication", "data structures", "unit tests", "vs code", "full stack development", "leadership"]
STOPWORDS = {"of", "and", "the", "with", "to", "for", "in", "on", "a", "an", "or", "at", "by"}
DATE_LIKE = re.compile(r"\d{1,2}/\d{4}|\b(19|20)\d{2}\b")
def clean_phrase(t):
    t = re.sub(r"[•·●▪◦–—*]", " ", t.lower())
    t = re.sub(r"\s+", " ", t).strip()
    changed = True
    while changed:
        changed = False
        for p in LEAD:
            if t.startswith(p):
                t = t[len(p):].strip()
                changed = True
    words = t.split()
    if (len(t) < 2 or len(words) > 4 or t in BLOCK_PHRASES or t.startswith(DROP_START)
            or any(w in BAD_WORDS for w in words)):
        return None
    return t
    if (len(t) < 2 or len(words) > 4 or t in BLOCK_PHRASES or t.startswith(DROP_START)
            or t in STOPWORDS or DATE_LIKE.search(t)
            or any(w in BAD_WORDS for w in words)):
        return None
def load():
    """Call once at server start."""
    global _nlp, _matcher, _norm, _scorer
    if _nlp is not None:
        return
    _nlp = spacy.load(NER_MODEL)
    skills = pd.read_csv(MASTER)["skill"].dropna().astype(str).tolist()
    skills = [s for s in skills if len(s) > 1 and not s.startswith(VAGUE_PREFIXES)]
    skills += EXTRA_SKILLS
    _matcher = PhraseMatcher(_nlp.vocab, attr="LOWER")
    _matcher.add("SKILL", list(_nlp.tokenizer.pipe(skills)))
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
        t = clean_phrase(sp.text)
        if t and t not in seen:
            seen.add(t)
            out.append(t)
    return out

def normalise(skills):
    load()
    return _norm.normalise(skills)

def score(job_skills, student_skills, preferred_skills=None):
    load()
    return _scorer.score(job_skills, student_skills, preferred_skills)

if __name__ == "__main__":
    job = """We are looking for a Software Engineering Intern. You will build REST APIs
    using Python and FastAPI, work with SQL databases, and use Git and Docker.
    Experience with machine learning is a plus."""
    cv = """Final year CS student. Projects: web app with React and Node.js, MySQL database,
    trained a TensorFlow model for image classification. Skills: Python, Git, Java."""

    jr, cr = extract_skills(job), extract_skills(cv)
    print("JOB raw:", jr)
    print("CV raw: ", cr)
    j, c = normalise(jr), normalise(cr)
    print("JOB norm:", j)
    print("CV norm: ", c)
    print(score(j, c))