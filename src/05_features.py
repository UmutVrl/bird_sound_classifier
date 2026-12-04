import numpy as np, pandas as pd, librosa, soundfile as sf
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SR = 22050
c = pd.read_csv(ROOT / "data" / "clips.csv")

mels = []
for name in c["clip"]:
    y, _ = sf.read(ROOT / "data" / "clips" / name, dtype="float32")
    m = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=512, n_mels=64)
    mels.append(librosa.power_to_db(m))

mels = np.stack(mels).astype("float32")
np.save(ROOT / "data" / "mels.npy", mels)
print(mels.shape, mels.min(), mels.max())

mx = mels.max(axis=(1, 2))
bad = np.where(mx < 0)[0]
print(len(bad), c.iloc[bad]["clip"].tolist()[:10])

print(np.percentile(mx, [0, 1, 5, 10, 25, 50, 75]).round(1))
order = np.argsort(mx)[:10]
for i in order:
    print(round(float(mx[i]), 1), c.iloc[i]["clip"])
print(c.iloc[np.where(mx < 0)[0]]["species"].value_counts())