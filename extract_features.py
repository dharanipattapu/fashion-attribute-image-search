import sys, os
import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.feature_utils import extract_hog, extract_lbp, extract_color_histogram, extract_orb

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'images'))
LABELS_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'labels.csv'))
OUTPUT_FEATURE_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'output', 'feature_vectors.npy'))

def extract_all_features():
    df = pd.read_csv(LABELS_FILE)
    features_list = []
    labels = []
    for idx, row in df.iterrows():
        image_path = os.path.join(DATA_DIR, str(row['image_name']))
        img = cv2.imread(image_path)
        if img is None:
            print(f"Warning: Could not open {image_path}")
            continue
        img = cv2.resize(img, (128, 128))
        hog_features = extract_hog(img)
        lbp_features = extract_lbp(img)
        color_features = extract_color_histogram(img)
        orb_features = extract_orb(img)
        combined_features = np.hstack([hog_features, lbp_features, color_features, orb_features])
        features_list.append(combined_features.astype(np.float32))
        labels.append(row['label'])
    features_array = np.vstack(features_list)
    np.save(OUTPUT_FEATURE_FILE, features_array)
    print(f"Extracted features for {len(features_array)} images.")
    return features_array, labels

if __name__ == "__main__":
    extract_all_features()
