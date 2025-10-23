import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import cv2
import os

# Load model
MODEL_PATH = "results/lfw_mobilenetv2_finetuned.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Class names (the 15 people your model trained on)
CLASS_NAMES = [
    'Abdullah_Gul', 'Alejandro_Toledo', 'George_W_Bush', 'Gerhard_Schroeder',
    'Gloria_Macapagal_Arroyo', 'Hugo_Chavez', 'Jacques_Chirac', 'Jean_Chretien',
    'John_Howard', 'Junichiro_Koizumi', 'Luiz_Inacio_Lula_da_Silva',
    'Pervez_Musharraf', 'Tony_Blair', 'Vladimir_Putin', 'Vicente_Fox'
]

st.set_page_config(page_title="Face Recognition LFW", page_icon="🧠", layout="centered")

st.title("🧠 Face Recognition using MobileNetV2 + PCA (LFW Dataset)")
st.write("Upload an image and let the trained model identify the person!")

uploaded_file = st.file_uploader("📸 Upload a face image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    img = np.array(image)
    img = cv2.resize(img, (96, 96))
    img = img / 255.0
    # Convert RGBA to RGB if needed
    if img.shape[-1] == 4:
        img = img[..., :3]

    # Expand dimensions for model input
    img = np.expand_dims(img, axis=0)

    # Predict
    prediction = model.predict(img)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)
    st.markdown(f"### ✅ Predicted Person: **{CLASS_NAMES[class_index]}**")
    st.markdown(f"### 🔹 Confidence: **{confidence*100:.2f}%**")
else:
    st.info("Please upload a clear face image to begin prediction.")
