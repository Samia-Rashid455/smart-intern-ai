"""Fixed clean_phrase for smartintern_ml.py (drop-in replacement for the old function and its constants).

What changed (see review document, items 15-19):
  * single-letter / short languages (C, R, Go) are allowed through (the NER decides, not a length check)
  * real skills that start with a task verb or contain a "bad" word are protected (KEEP set + master-list `known`)
  * the date and stopword filters now actually run (they were dead code after an early `return`)
  * BAD_WORDS no longer deletes anything containing "team" or "experience"
"""
import re

LEAD = ("build ", "building ", "develop ", "developing ", "use ", "using ",
        "work with ", "working with ", "experience with ", "knowledge of ",
        "familiarity with ", "proficiency in ", "design ", "implement ")
# Phrases starting with these verbs are tasks, not skills
DROP_START = ("maintain ", "resolve ", "supporting ", "support ", "test ", "modernizing ",
              "assist ", "write ", "contribute ", "participate ", "help ", "ensure ")
BAD_WORDS = {"student", "students", "year", "years", "intern", "internship",
             "degree", "university", "we", "you"}
DROP_EXACT = {"experience", "team", "skills", "knowledge"} | {p.strip() for p in LEAD}   # bare verbs such as "use"
BLOCK_PHRASES = {"practical skills", "computer science", "information technology",
                 "software solutions", "legacy modernization", "programming languages",
                 "modern programming languages", "attention to detail"}
STOPWORDS = {"of", "and", "the", "with", "to", "for", "in", "on", "a", "an", "or", "at", "by"}
DATE_LIKE = re.compile(r"\d{1,2}/\d{4}|\b(19|20)\d{2}\b")

# Short skill names that are real. Only trusted when they come from the NER, never from the PhraseMatcher
# (a matcher pattern "c" or "go" would fire on ordinary words).
SHORT_OK = {"c", "r", "go"}
# Real skills that begin with a verb-like word. Extend this from the dev set, not from one posting.
KEEP = {"support vector machine", "support vector machines", "test driven development",
        "test-driven development", "test automation", "design patterns", "design pattern",
        "design systems", "build tools", "team management", "team leadership"}


def clean_phrase(t, known=frozenset()):
    """Return a cleaned skill string or None. `known` = set of master-list skills (lower-case)."""
    t = re.sub(r"[\u2022\u00b7\u25cf\u25aa\u25e6\u2013\u2014*]", " ", t.lower())
    t = re.sub(r"\s+", " ", t).strip()
    if t in KEEP or t in known or t in SHORT_OK:
        return t
    changed = True
    while changed:
        changed = False
        for p in LEAD:
            if t.startswith(p) and len(t) > len(p):
                t = t[len(p):].strip()
                changed = True
        if t in KEEP or t in known:
            return t
    words = t.split()
    if (len(t) < 2 and t not in SHORT_OK) or len(words) > 4 or not words:
        return None
    if (t in BLOCK_PHRASES or t in DROP_EXACT or t in STOPWORDS or t.startswith(DROP_START)
            or DATE_LIKE.search(t) or any(w in BAD_WORDS for w in words)):
        return None
    return t

# --- additions from the tuning postings ---
DROP_START = DROP_START + ("maintaining ", "collaborate ", "writing ")
BAD_WORDS = BAD_WORDS | {"attitude"}
