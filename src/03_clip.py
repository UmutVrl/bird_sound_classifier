import pandas as pd, librosa, soundfile as sf, numpy as np
from pathlib import Path

SR = 22050
L = SR * 5
MAX = 10

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
CLIP = ROOT / "data" / "clips"
CLIP.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "data" / "metadata.csv")
rows = []
for _, r in df.iterrows():
    path = RAW / r.file
    if not path.exists():
        print("missing:", path)
        continue
    try:
        y, _ = librosa.load(path, sr=SR, mono=True)
    except Exception as e:
        print("could not decode", r.file, repr(e))
        continue

    clips = [y[i:i + L] for i in range(0, len(y) - L + 1, L)]
    clips = sorted(clips, key=lambda c: -np.sqrt((c ** 2).mean()))[:MAX]
    for k, c in enumerate(clips):
        name = f"{r.species}_{r.id}_{k}.wav"
        sf.write(CLIP / name, c, SR)
        rows.append({"clip": name, "id": r.id, "species": r.species})

out = pd.DataFrame(rows)
out.to_csv(ROOT / "data" / "clips.csv", index=False)
print(out.species.value_counts())
print("recordings with clips:", out.id.nunique())