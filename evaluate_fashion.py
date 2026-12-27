# Dataset: Kaggle "Fashion Product Images (Small)"
# Put this file, feature_utils.py, styles.csv and the images/ folder together.
import os
import cv2
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from feature_utils import extract_hog, extract_lbp, extract_color_histogram

PER_CLASS = 300
CLASSES = ["Tshirts", "Shirts", "Casual Shoes", "Watches", "Handbags", "Kurtas"]

df = pd.read_csv("styles.csv", on_bad_lines="skip")
df = df[df.articleType.isin(CLASSES)]

X, y = [], []
for name in CLASSES:
    count = 0
    for item_id in df[df.articleType == name].id.sample(frac=1, random_state=42):
        img = cv2.imread(os.path.join("images", f"{item_id}.jpg"))
        if img is None:
            continue
        img = cv2.resize(img, (128, 128))
        X.append(np.hstack([extract_hog(img), extract_lbp(img),
                            extract_color_histogram(img)]))
        y.append(name)
        count += 1
        if count == PER_CLASS:
            break

X, y = np.array(X, dtype=np.float32), np.array(y)
print("Images used:", len(y))

models = {
    "Baseline": DummyClassifier(strategy="most_frequent"),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": make_pipeline(StandardScaler(), KNeighborsClassifier()),
    "SVM": make_pipeline(StandardScaler(), SVC()),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=cv)
    print(f"{name}: {scores.mean():.4f} (std {scores.std():.4f})")
