import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

FEATURE_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'output', 'feature_vectors.npy'))
LABELS_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'labels.csv'))
MODEL_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'output', 'model.pkl'))

def train_model():
    features = np.load(FEATURE_FILE)
    labels = pd.read_csv(LABELS_FILE)['label'].values
    X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)
    clf = RandomForestClassifier(n_estimators=100)
    clf.fit(X_train, y_train)
    print(f"Train accuracy: {clf.score(X_train, y_train)}")
    print(f"Test accuracy: {clf.score(X_test, y_test)}")
    joblib.dump(clf, MODEL_FILE)
    print("Model saved successfully.")

if __name__ == "__main__":
    train_model()
