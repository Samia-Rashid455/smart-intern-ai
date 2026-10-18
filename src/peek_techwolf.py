from datasets import load_dataset

ds = load_dataset("TechWolf/skill-extraction-tech")
print(ds)
split = "test" if "test" in ds else list(ds)[0]
print("Split used:", split)
print(ds[split].column_names)
for i in range(3):
    print(ds[split][i])