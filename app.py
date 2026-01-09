import streamlit as st
import pandas as pd
import os

PROJECT_TITLE = "Fashion ML: Attribute-based Image Search"
LABELS_FILE = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'labels.csv'))
DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'images'))
MAX_COLS = 5  # images per row

st.title(PROJECT_TITLE)

try:
    df = pd.read_csv(LABELS_FILE)
except Exception as e:
    st.error("Could not load image data.")
    st.stop()

if df.empty:
    st.warning("The labels CSV is empty!")
    st.stop()

color = st.selectbox("Select Color", options=["Any"] + sorted(df['color'].dropna().unique().tolist()))
pattern = st.selectbox("Select Pattern", options=["Any"] + sorted(df['pattern'].dropna().unique().tolist()))
texture = st.selectbox("Select Texture", options=["Any"] + sorted(df['texture'].dropna().unique().tolist()))
label = st.selectbox("Select Label", options=["Any"] + sorted(df['label'].dropna().unique().tolist()))

def filter_df(df, attr, val):
    if val == "Any":
        return df
    else:
        return df[df[attr] == val]

filtered_df = filter_df(df, 'color', color)
filtered_df = filter_df(filtered_df, 'label', label)
filtered_df = filter_df(filtered_df, 'pattern', pattern)
filtered_df = filter_df(filtered_df, 'texture', texture)


st.write(f"Found {len(filtered_df)} images matching criteria.")

image_names = filtered_df['image_name'].tolist()
for i in range(0, len(image_names), MAX_COLS):
    img_row = image_names[i:i+MAX_COLS]
    cols = st.columns(len(img_row))
    for col, img_name in zip(cols, img_row):
        img_path = os.path.join(DATA_DIR, str(img_name))
        if os.path.exists(img_path):
            col.image(img_path, use_container_width=True)  # No caption!
