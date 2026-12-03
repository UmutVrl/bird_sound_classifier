import pandas as pd, json
from pathlib import Path
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
c = pd.read_csv(ROOT / "data" / "clips.csv")
rec = c.drop_duplicates("id")[["id", "species"]]

train, rest = train_test_split(rec, test_size=0.3, stratify=rec.species, random_state=42)
val, test = train_test_split(rest, test_size=0.5, stratify=rest.species, random_state=42)

split = {"train": train.id.tolist(), "val": val.id.tolist(), "test": test.id.tolist()}
json.dump(split, open(ROOT / "data" / "split.json", "w"))

for name, ids in split.items():
    print(name, len(ids), "recordings", c[c.id.isin(ids)].species.value_counts().to_dict())


assert not set(split["train"]) & set(split["val"])
assert not set(split["train"]) & set(split["test"])
assert not set(split["val"]) & set(split["test"])