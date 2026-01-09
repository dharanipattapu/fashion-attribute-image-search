import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

def extract_hog(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    features = hog(gray, orientations=8, pixels_per_cell=(16,16),
                   cells_per_block=(1,1), visualize=False, feature_vector=True)
    return features

def extract_lbp(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    radius = 1
    n_points = 8 * radius
    lbp = local_binary_pattern(gray, n_points, radius, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, n_points + 3), density=True)
    return hist

def extract_color_histogram(img):
    hist = cv2.calcHist([img], [0, 1, 2], None, [8,8,8], [0,256,0,256,0,256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist

def extract_orb(img, max_features=500):
    orb = cv2.ORB_create(nfeatures=max_features)
    kp, des = orb.detectAndCompute(img, None)
    if des is None:
        return np.zeros(max_features*32)
    flat = des.flatten()
    if flat.size < max_features*32:
        flat = np.pad(flat, (0, max_features*32 - flat.size), 'constant')
    return flat
