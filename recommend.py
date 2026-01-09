import sys, os
import numpy as np
import cv2
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.feature_utils import extract_hog, extract_lbp, extract_color_histogram, extract_orb

FEATURE_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'output', 'feature_vectors.npy'))
LABELS_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'labels.csv'))
IMAGE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'images'))

def extract_features_for_image(img_path):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {img_path}")
    img = cv2.resize(img, (128, 128))
    hog_features = extract_hog(img)
    lbp_features = extract_lbp(img)
    color_features = extract_color_histogram(img)
    orb_features = extract_orb(img)
    combined_features = np.hstack([hog_features, lbp_features, color_features, orb_features])
    return combined_features.astype(np.float32)

def load_data():
    features = np.load(FEATURE_FILE)
    df = pd.read_csv(LABELS_FILE)
    image_names = df['image_name'].values
    return features, image_names

def recommend_similar_images(query_img_path, k=5):
    features, image_names = load_data()
    query_features = extract_features_for_image(query_img_path).reshape(1, -1)
    nn = NearestNeighbors(n_neighbors=k, metric='euclidean')
    nn.fit(features)
    distances, indices = nn.kneighbors(query_features)
    recommendations = [image_names[idx] for idx in indices[0]]
    return recommendations

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python recommend.py path_to_query_image.jpg")
        sys.exit(1)
    query_image_path = sys.argv[1]
    results = recommend_similar_images(query_image_path)
    print("Recommended Similar Images:")
    for img_name in results:
        print(img_name)
