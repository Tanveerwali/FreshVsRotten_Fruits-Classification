import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image, ImageOps
import os

# Page config
st.set_page_config(page_title="Fresh vs Rotten Fruits", layout="centered")

st.title("🍎 Fresh vs Rotten Fruits Classifier")
st.write("Upload an image of a fruit and the model will tell you if it's fresh or rotten.")

# Load model
MODEL_PATH = "models/fresh_vs_rotten.h5"
if not os.path.exists(MODEL_PATH):
    st.error(f"Model not found! Make sure {MODEL_PATH} exists.")
else:
    model = tf.keras.models.load_model(MODEL_PATH)

# Upload image
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")

    # Preprocess for EfficientNet-B0
    img_resized = img.resize((224, 224))
    x = np.array(img_resized) / 255.0
    x = np.expand_dims(x, axis=0)  # add batch dimension

    # Predict
    prediction = model.predict(x)[0][0]

    if prediction < 0.5:
        label = "Fresh 🍏"
        color = "green"
    else:
        label = "Rotten 🍌"
        color = "red"

    # Add colored border
    border_size = 15
    bordered_img = ImageOps.expand(img, border=border_size, fill=color)

    # Display image
    st.image(bordered_img, caption=f"Prediction: {label}", use_column_width=True)

    # Optional: show confidence
    confidence = prediction if prediction > 0.5 else 1 - prediction
    st.write(f"Confidence: {confidence*100:.2f}%")