import pandas as pd
ev = pd.read_csv("data/eval/resume_fit_scores.csv")
print("Share of pairs with score 0:", round((ev.smart == 0).mean(), 3))
print(ev.groupby("bucket").apply(lambda g: (g.smart == 0).mean()).round(3))
nz = ev[ev.smart > 0]
print("Pairs with score > 0:", len(nz))
print(nz.groupby("bucket")["smart"].mean().round(2))
