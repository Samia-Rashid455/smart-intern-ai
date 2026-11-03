import smartintern_ml as ml

text = open("data/eval/my_resume.txt", encoding="utf-8").read()
student = ml.normalise(ml.extract_skills(text))

# Hand-written skill lists, like chips a company would confirm.
jobs = {
    "Backend intern (DevSectors)": ["api integration", "python", "java", "javascript", "typescript",
        "kotlin", "agile", "database integration", "troubleshooting", "debugging", "web services",
        "data structures", "algorithms", "object-oriented programming", "software development",
        "backend development", "problem solving", "communication"],
    "Web developer intern": ["html", "css", "javascript", "react", "node.js", "rest api",
        "git", "mysql", "problem solving", "teamwork"],
    "Data science intern": ["python", "pandas", "numpy", "sql", "machine learning",
        "scikit-learn", "statistics", "data visualization", "tableau", "deep learning", "pytorch"],
    "Android developer intern": ["kotlin", "java", "android", "firebase", "git", "flutter"],
    "Graphic design intern": ["photoshop", "illustrator", "figma", "canva", "typography"],
}

print("Student skills:", len(student), "\n")
for name, skills in jobs.items():
    r = ml.score(skills, student)
    print(f"{r['match_pct']:5.1f}%  {name}")
    print("        gap:", r["gap"])