import smartintern_ml as ml

text = open("data/eval/my_resume.txt", encoding="utf-8").read()
student = ml.normalise(ml.extract_skills(text))

jobs = {
    # Expect HIGH: she has most of these
    "data_science": {
        "required": ["python", "machine learning", "pandas", "numpy",
                     "scikit-learn", "sql", "data structures", "problem solving"],
        "preferred": ["tensorflow", "aws"],
    },
    # Expect LOW: clearly different field
    "embedded_firmware": {
        "required": ["c", "c++", "embedded systems", "microcontrollers",
                     "rtos", "assembly", "debugging", "hardware interfacing"],
        "preferred": ["python"],
    },
    # Expect LOW-MEDIUM: front-end/mobile, partial overlap
    "ios_mobile": {
        "required": ["swift", "ios development", "xcode", "ui design",
                     "javascript", "git", "problem solving"],
        "preferred": ["react"],
    },
}

for name, j in jobs.items():
    r = ml.score(j["required"], student, preferred_skills=j["preferred"])
    print(f"\n{name}: {r['match_pct']}%")
    print("  matched:", r["matched"])
    print("  gap:    ", r["gap"])