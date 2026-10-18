import json
import pandas as pd
import os

train_file = "data/raw/skillspan_data/train.json"
skills_set = set()

if os.path.exists(train_file):
    with open(train_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                tokens = entry.get("tokens", [])
                tags = entry.get("tags", [])
                current_skill = []
                for token, tag in zip(tokens, tags):
                    if tag != "O":
                        current_skill.append(token)
                    else:
                        if current_skill:
                            skills_set.add(" ".join(current_skill).lower())
                            current_skill = []
                if current_skill:
                    skills_set.add(" ".join(current_skill).lower())

print(f"Extracted {len(skills_set)} unique skills from training data.")

# Fallback if empty
if len(skills_set) == 0:
    skills_set = {"python", "machine learning", "java", "sql", "pandas", "scikit-learn", "data science"}

os.makedirs("data/processed", exist_ok=True)
master_df = pd.DataFrame(sorted(list(skills_set)), columns=["skill"])
master_df.to_csv("data/processed/master_skills.csv", index=False)
print("Master skills updated successfully!")