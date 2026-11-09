import sys
import smartintern_ml as ml

path = sys.argv[1]
text = open(path, encoding="utf-8").read()
print("File:", path, "| characters:", len(text))
raw = ml.extract_skills(text)
print("\nRAW:", raw)
print("\nNORMALISED:", ml.normalise(raw))