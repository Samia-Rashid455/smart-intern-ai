import smartintern_ml as ml

text = open("data/eval/my_resume.txt", encoding="utf-8").read()
print("Text length:", len(text), "characters")

raw = ml.extract_skills(text)
print("\nRAW:", raw)
print("\nNORMALISED:", ml.normalise(raw))