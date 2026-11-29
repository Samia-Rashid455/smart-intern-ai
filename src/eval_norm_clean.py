import pandas as pd
d = pd.read_csv("data/eval/norm_labels.csv").dropna(subset=["correct_skill"])
d["c"] = d["correct_skill"].str.strip().str.lower()
d["o"] = d["system_output"].fillna("").str.strip().str.lower()
d["r"] = d["raw_phrase"].str.strip().str.lower()
inlist = d[d["c"] != "none"]
absent = d[d["c"] == "none"]
print("rows labelled:", len(d))
print("gold in our list:", round(len(inlist) / len(d), 3))
print("accuracy_all:", round((d["c"] == d["o"]).mean(), 3))
print("accuracy_when_gold_in_list:", round((inlist["c"] == inlist["o"]).mean(), 3))
print("not_present_wrongly_mapped:", round((absent["o"] != absent["r"]).mean(), 3) if len(absent) else "n/a")