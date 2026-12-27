import os
import sys
import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]
try:
    from feature_utils import extract_hog, extract_lbp, extract_color_histogram, extract_orb
except ImportError:
    from utils.feature_utils import extract_hog, extract_lbp, extract_color_histogram, extract_orb

# works for a flat folder and for the scripts/ + data/ layout
if os.path.isfile(os.path.join(HERE, "labels.csv")):
    BASE, DATA = HERE, HERE
else:
    BASE, DATA = ROOT, os.path.join(ROOT, "data")
IMAGE_DIRS = [DATA, os.path.join(DATA, "images")]


def find_image(name):
    for folder in IMAGE_DIRS:
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            return path
    return None


def load_data():
    df = pd.read_csv(os.path.join(DATA, "labels.csv"))
    print("Rows in labels.csv:", len(df))
    df = df.drop_duplicates(subset="image_name")
    print("Unique image names:", len(df))
    X, y = [], []
    for _, row in df.iterrows():
        path = find_image(str(row["image_name"]).strip())
        label = str(row["label"]).strip()
        if path is None or label in ("label", "nan", ""):
            continue
        img = cv2.imread(path)
        if img is None:
            continue
        img = cv2.resize(img, (128, 128))
        features = np.hstack([extract_hog(img), extract_lbp(img),
                              extract_color_histogram(img), extract_orb(img)])
        X.append(features.astype(np.float32))
        y.append(label)
    return np.array(X), np.array(y)


def main():
    X, y = load_data()
    if len(y) == 0:
        raise SystemExit("No images found. Check IMAGE_DIRS.")

    # keep only classes with at least 5 images, needed for 5-fold validation
    names, counts = np.unique(y, return_counts=True)
    keep = np.isin(y, names[counts >= 5])
    X, y = X[keep], y[keep]
    if len(np.unique(y)) < 2:
        raise SystemExit("Need at least 2 categories with 5 or more images each.")
    print("Images used:", len(y))
    print(pd.Series(y).value_counts())

    models = {
        "Baseline (majority class)": DummyClassifier(strategy="most_frequent"),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "KNN": KNeighborsClassifier(),
        "SVM": SVC(),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    for name, model in models.items():
        acc = cross_val_score(model, X, y, cv=cv)
        bal = cross_val_score(model, X, y, cv=cv, scoring="balanced_accuracy")
        results[name] = bal.mean()
        print(f"{name}: accuracy {acc.mean():.4f} (std {acc.std():.4f}), "
              f"balanced accuracy {bal.mean():.4f}")

    best = max((n for n in results if not n.startswith("Baseline")), key=results.get)
    joblib.dump(models[best].fit(X, y), os.path.join(BASE, "model.pkl"))
    print("Best model saved:", best)


if __name__ == "__main__":
    main()
