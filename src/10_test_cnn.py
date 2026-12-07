import numpy as np, pandas as pd, json, torch, torch.nn as nn
from pathlib import Path
from sklearn.metrics import f1_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parent.parent
c = pd.read_csv(ROOT / "data" / "clips.csv")
mels = np.load(ROOT / "data" / "mels.npy")
split = json.load(open(ROOT / "data" / "split.json"))

ck = torch.load(ROOT / "cnn.pt", weights_only=False)
labels, mu, sd = ck["labels"], ck["mu"], ck["sd"]

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

net = nn.Sequential(block(1, 16), block(16, 32), block(32, 64),
                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 3))
net.load_state_dict(ck["state"])
net.eval()

te = c["id"].isin(split["test"]).values
y = c["species"].values[te]
X = torch.tensor((mels[te] - mu) / sd, dtype=torch.float32).unsqueeze(1)

with torch.no_grad():
    p = net(X).argmax(1).numpy()
pred = np.array(labels)[p]

print("test clips:", te.sum())
print("CNN test macro-F1", round(f1_score(y, pred, average="macro"), 3))
print(confusion_matrix(y, pred, labels=labels))
print(classification_report(y, pred, labels=labels))