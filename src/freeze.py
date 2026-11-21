import glob, hashlib, json, os, sys, time

D = os.environ.get("EVAL_DIR", "data/eval")
REC = f"{D}/freeze_record.json"
FILES = ["src/smartintern_ml.py", "src/normalisation.py", "src/scorer.py", "src/cleaning.py",
         "models/skill_vectors.npy", "data/processed/master_skills.csv"] + \
        sorted(glob.glob("models/ner/model-best/**/*", recursive=True))

def hashes():
    out = {}
    for f in FILES:
        if os.path.isfile(f):
            out[f] = hashlib.sha256(open(f, "rb").read()).hexdigest()
    return out

def check():
    """Return True only if every frozen file is unchanged."""
    if not os.path.exists(REC):
        print("No freeze record. Run: python src/freeze.py make"); return False
    old = json.load(open(REC))["hashes"]
    new = hashes()
    bad = [f for f in set(old) | set(new) if old.get(f) != new.get(f)]
    for f in sorted(bad):
        print("CHANGED SINCE FREEZE:", f)
    return not bad

if __name__ == "__main__":
    if sys.argv[1:] == ["make"]:
        if os.path.exists(REC):
            raise SystemExit("Freeze record already exists. Not overwritten.")
        os.makedirs(D, exist_ok=True)
        h = hashes()
        json.dump({"date": time.strftime("%Y-%m-%d %H:%M"), "hashes": h}, open(REC, "w"), indent=1)
        print(f"Freeze record saved: {len(h)} files, {REC}")
    else:
        print("Freeze OK: nothing changed" if check() else "FREEZE BROKEN")