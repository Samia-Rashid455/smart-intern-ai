import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

skills = pd.read_csv("data/processed/master_skills.csv")["skill"].dropna().astype(str).tolist()
model = SentenceTransformer("all-MiniLM-L6-v2")
vecs = model.encode(skills, batch_size=128, show_progress_bar=True, normalize_embeddings=True)
np.save("models/skill_vectors.npy", vecs)
print("Saved", vecs.shape)