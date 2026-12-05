import joblib
from sklearn.metrics import f1_score, confusion_matrix, classification_report
import numpy as np, pandas as pd, json
from pathlib import Path
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.metrics import f1_score, confusion_matrix

# load
ROOT = Path(__file__).resolve().parent.parent
c = pd.read_csv(ROOT / "data" / "clips.csv") # list the clips
mels = np.load(ROOT / "data" / "mels.npy") # spectrogram shape (1939, 64, 216)
split = json.load(open(ROOT / "data" / "split.json")) # list of train, validation and test recordings

# features and labels
X = np.concatenate([mels.mean(axis=2), mels.std(axis=2)], axis=1) # spec values into 128 numbers
# 128 = 64 mel avg + 64 mel std)
y = c["species"].values
labels = sorted(set(y)) # blackbird, great_tit, robin

# masks
is_train = c["id"].isin(split["train"]).values
is_val = c["id"].isin(split["val"]).values
is_test = c["id"].isin(split["test"]).values
print(X.shape, is_train.sum(), is_val.sum(), is_test.sum(), len(c))

# training
fit = is_train | is_val
model = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced"))
model.fit(X[fit], y[fit])

pred = model.predict(X[is_test])
print("test macro-F1", round(f1_score(y[is_test], pred, average="macro"), 3))
print(confusion_matrix(y[is_test], pred))
print(classification_report(y[is_test], pred, target_names=labels))

joblib.dump({"model": model, "labels": labels}, ROOT / "model.joblib")