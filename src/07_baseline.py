import numpy as np, pandas as pd, json
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
c = pd.read_csv(ROOT / "data" / "clips.csv")
mels = np.load(ROOT / "data" / "mels.npy")
split = json.load(open(ROOT / "data" / "split.json"))

X = np.concatenate([mels.mean(axis=2), mels.std(axis=2)], axis=1)
y = c["species"].values
g = c["id"].values
tr = c["id"].isin(split["train"]).values
va = c["id"].isin(split["val"]).values
labels = sorted(set(y))
print("labels:", labels, "features:", X.shape)

models = {
    "dummy": DummyClassifier(strategy="most_frequent"),
    "svm_linear": make_pipeline(StandardScaler(), SVC(kernel="linear", class_weight="balanced")),
    "svm_rbf": make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced")),
}
for name, m in models.items():
    cv = cross_val_score(m, X[tr], y[tr], groups=g[tr], cv=GroupKFold(5), scoring="f1_macro")
    m.fit(X[tr], y[tr])
    p = m.predict(X[va])
    print(name, "CV macro-F1", cv.mean().round(3), "+-", cv.std().round(3),
          "| val macro-F1", round(f1_score(y[va], p, average="macro"), 3))
    print(confusion_matrix(y[va], p, labels=labels))