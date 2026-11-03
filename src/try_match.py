import smartintern_ml as ml

# Job skills = the chips the company would confirm after extraction.
# I removed the vague ones (secure engineering practices, server-side logic,
# database interactions, software engineering principles), as a company would.
job_required = ["api integration", "python", "java", "javascript", "typescript", "kotlin",
                "agile", "database integration", "troubleshooting", "debugging",
                "web services", "data structures", "algorithms", "object-oriented programming",
                "software development", "backend development", "problem solving",
                "communication"]
job_preferred = ["aws", "docker"]        # the posting calls these "advantageous"

text = open("data/eval/my_resume.txt", encoding="utf-8").read()
student = ml.normalise(ml.extract_skills(text))

result = ml.score(job_required, student, preferred_skills=job_preferred)
print("Student skills:", len(student))
print("MATCH %:", result["match_pct"])
print("MATCHED:", result["matched"])
print("GAP:", result["gap"])