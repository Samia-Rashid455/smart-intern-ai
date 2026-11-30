# smart-intern-ai

Skill extraction, normalisation and scoring for SmartIntern. The package finds skills in job postings and CVs, maps them to a common skill list, and scores how well a student's skills match a posting.

## How to use (ML package)

Setup:

    pip install -r requirements.txt
    pip install pytest

Example:

    import smartintern_ml as m

    job = m.normalise(m.extract_skills(job_text))
    cv = m.normalise(m.extract_skills(cv_text))
    result = m.score(job, cv)
    # result: match_pct, matched, gap, via, status

Notes:
- Call load() once at server start (it also loads automatically on first use).
- The models run offline. Set HF_HUB_OFFLINE=1 if there is no internet.
- Run tests with: pytest tests -q
- Model files are shared via Google Drive.

## Evaluation

Evaluation scripts (eval_v2.py, freeze.py) must not be run on real labelled pairs before supervisor sign-off. eval_v2.py refuses to run without SIGNED_OFF.txt and an unbroken freeze record.

## Data attribution

This service uses the ESCO classification of the European Commission (http://ec.europa.eu/esco). The skill list in master_skills.csv is an adapted version of ESCO and has been modified.

This project uses information from the O*NET 31.0 Database by the U.S. Department of Labor, Employment and Training Administration (USDOL/ETA), used under the CC BY 4.0 license (https://creativecommons.org/licenses/by/4.0/). The skill list was modified: example technologies were extracted, cleaned, lower-cased and merged with ESCO skills. O*NET is a trademark of USDOL/ETA. USDOL/ETA has not approved or endorsed these modifications.

Skill extraction was trained and evaluated on the TECH part of SkillSpan (Zhang et al., NAACL 2022), used under the CC BY 4.0 license. The Skill and Knowledge tags were merged into a single SKILL label.

Skill normalisation was tested on skill-extraction-tech (Decorte et al., 2022), used under the CC BY 4.0 license. Its labels use ESCO v1.1.0.

Note: soft skills (for example communication, teamwork, problem solving) are ignored in the match score; only technical skills are compared.
