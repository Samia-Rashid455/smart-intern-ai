import json
import pandas as pd
import spacy
from spacy.matcher import PhraseMatcher
import os

# 1. Load spaCy and master skills
nlp = spacy.load("en_core_web_sm")
matcher = PhraseMatcher(nlp.vocab, attr="LOWER")

master_path = "data/processed/master_skills.csv"
if os.path.exists(master_path):
    master_skills_df = pd.read_csv(master_path)
    patterns = [nlp.make_doc(str(skill)) for skill in master_skills_df["skill"]]
    matcher.add("SKILL", patterns)

# 2. Locate SkillSpan test dataset dynamically
possible_paths = [
    "data/raw/skillspan_data/test.json",
    "data/raw/test.json",
    "skillspan_data/test.json"
]

test_file = None
for path in possible_paths:
    if os.path.exists(path):
        test_file = path
        break

if not test_file:
    print("Error: Could not find test.json.")
else:
    print(f"Found test file at: {test_file}")
    
    # Load JSON lines file safely
    test_data = []
    with open(test_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                test_data.append(json.loads(line))

    # 3. Evaluate baseline
    total_gold_skills = 0
    total_pred_skills = 0
    true_positives = 0

    for entry in test_data:
        tokens = entry.get("tokens", [])
        tags = entry.get("tags", [])
        text = " ".join(tokens)
        
        gold_skills = set()
        current_gold = []
        for token, tag in zip(tokens, tags):
            if tag != "O":
                current_gold.append(token)
            else:
                if current_gold:
                    gold_skills.add(" ".join(current_gold).lower())
                    current_gold = []
        if current_gold:
            gold_skills.add(" ".join(current_gold).lower())

        doc = nlp(text)
        matches = matcher(doc)
        pred_skills = set()
        for _, start, end in matches:
            pred_skills.add(doc[start:end].text.lower())

        total_gold_skills += len(gold_skills)
        total_pred_skills += len(pred_skills)
        true_positives += len(gold_skills.intersection(pred_skills))

    precision = true_positives / total_pred_skills if total_pred_skills > 0 else 0
    recall = true_positives / total_gold_skills if total_gold_skills > 0 else 0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

    print(f"--- Baseline Evaluation Results ---")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    