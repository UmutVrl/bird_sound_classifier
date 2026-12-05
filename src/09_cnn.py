import numpy as np, pandas as pd, json, torch, torch.nn as nn
from pathlib import Path
from sklearn.metrics import f1_score, confusion_matrix

torch.manual_seed(0); np.random.seed(0)
ROOT = Path(__file__).resolve().parent.parent
c = pd.read_csv(ROOT / "data" / "clips.csv")
mels = np.load(ROOT / "data" / "mels.npy")
split = json.load(open(ROOT / "data" / "split.json"))

labels = sorted(set(c["species"]))
y = c["species"].map({l: i for i, l in enumerate(labels)}).values
tr = c["id"].isin(split["train"]).values
va = c["id"].isin(split["val"]).values

mu, sd = mels[tr].mean(), mels[tr].std()
X = torch.tensor((mels - mu) / sd, dtype=torch.float32).unsqueeze(1)
Y = torch.tensor(y)

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))

net = nn.Sequential(block(1, 16), block(16, 32), block(32, 64),
                    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 3))

counts = np.bincount(y[tr])
w = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float32)
loss_fn = nn.CrossEntropyLoss(weight=w)
opt = torch.optim.Adam(net.parameters(), 1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)

tri = np.where(tr)[0]
best = 0
for ep in range(30):
    net.train()
    np.random.shuffle(tri)
    for i in range(0, len(tri), 32):
        b = tri[i:i + 32]
        xb = torch.roll(X[b], int(np.random.randint(-20, 20)), dims=3)
        opt.zero_grad()
        loss_fn(net(xb), Y[b]).backward()
        opt.step()
    sched.step()
    net.eval()
    with torch.no_grad():
        p = net(X[va]).argmax(1).numpy()
    f1 = f1_score(y[va], p, average="macro")
    print(ep, round(f1, 3))
    if f1 > best:
        best = f1
        torch.save({"state": net.state_dict(), "mu": mu, "sd": sd, "labels": labels}, ROOT / "cnn.pt")
print("best val macro-F1", round(best, 3))