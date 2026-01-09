# Fashion Attribute-Based Image Search System 👗🖼️

A Machine Learning and Computer Vision–based application that allows users to search and explore fashion images using visual attributes such as **color, pattern, texture, and category**. The system also supports **content-based image retrieval** using visual similarity.

---

## 🚀 Project Overview

The **Fashion Attribute-Based Image Search System** enables intelligent browsing of fashion images by extracting visual features from images and using machine learning models for classification and similarity search. The application provides an interactive **Streamlit web interface** for real-time filtering and image exploration.

---

## ✨ Key Features

- 🔍 Attribute-based image search (Color, Pattern, Texture, Label)
- 🧠 Machine Learning–based image classification
- 🖼️ Content-Based Image Retrieval (CBIR) using visual similarity
- 📊 Feature extraction using computer vision techniques
- 🌐 Interactive Streamlit web application
- ⚡ Fast and lightweight implementation

---

## 🧠 Technologies & Tools Used

- **Programming Language:** Python  
- **Web Framework:** Streamlit  
- **Computer Vision:** OpenCV, scikit-image  
- **Machine Learning:** Scikit-learn  
- **Data Handling:** NumPy, Pandas  

---

## 🔬 Feature Extraction Techniques

The system extracts and combines multiple visual features:

- **HOG (Histogram of Oriented Gradients)** – shape and structure
- **LBP (Local Binary Patterns)** – texture analysis
- **Color Histograms** – color distribution
- **ORB (Oriented FAST and Rotated BRIEF)** – keypoint-based features

---

## 🤖 Machine Learning Models

- **Random Forest Classifier** – image classification
- **K-Nearest Neighbors (KNN)** – visual similarity search

---

## 📂 Project Structure
fashion-attribute-image-search/
│
├── app/
│ └── app.py # Streamlit web application
│
├── data/
│ ├── images/ # Fashion images
│ └── labels.csv # Image attributes and labels
│
├── utils/
│ └── feature_utils.py # Feature extraction functions
│
├── scripts/
│ ├── extract_features.py # Feature extraction script
│ ├── train_model.py # Model training script
│ └── recommend.py # Image recommendation script
│
├── output/
│ ├── feature_vectors.npy # Extracted feature vectors
│ └── model.pkl # Trained ML model
│
├── requirements.txt
└── README.md
