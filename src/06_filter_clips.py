import numpy as np, pandas as pd, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
THR = -25
csv = ROOT / "data" / "clips.csv"
bak = ROOT / "data" / "clips_all.csv"
if not bak.exists():
    shutil.copy(csv, bak)

c = pd.read_csv(bak)
mels = np.load(ROOT / "data" / "mels.npy") if len(c) == np.load(ROOT / "data" / "mels.npy").shape[0] else None
assert mels is not None, "mels.npy does not match clips_all.csv, rerun features.py first"

keep = mels.max(axis=(1, 2)) >= THR
print("dropped:", (~keep).sum(), c[~keep]["species"].value_counts().to_dict())
c[keep].to_csv(csv, index=False)
np.save(ROOT / "data" / "mels.npy", mels[keep])
print("kept:", keep.sum())