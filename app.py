import streamlit as st
import cv2
import pytesseract
from PIL import Image
import numpy as np
import re
import nltk
import spacy # type: ignore
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import matplotlib.pyplot as plt
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F


# Download NLP models
nltk.download('punkt')
spacy_model = spacy.load("en_core_web_sm")



model_name = "SamLowe/roberta-base-go_emotions"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)

def detect_emotions(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = F.softmax(logits, dim=1).squeeze()
    labels = model.config.id2label
    return sorted(
        [{"label": labels[i], "score": probs[i].item()} for i in range(len(probs))],
        key=lambda x: x["score"], reverse=True
    )


# Streamlit UI
st.set_page_config(page_title="Mental Health Emotion Detector", layout="centered")
st.title("Mental Health Emotion Detector")
st.write("Upload a handwritten note or poster to analyze emotional tone.")

# File uploader
uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Extract and Analyze Text"):
        with st.spinner("Processing..."):

            # Convert image to grayscale
            img_array = np.array(image)
            gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)

            # Extract text
            raw_text = pytesseract.image_to_string(gray)

            # Clean text
            def clean(text):
                text = text.lower()
                text = re.sub(r"\n+", " ", text)
                text = re.sub(r"[^a-zA-Z\s]", "", text)
                return text.strip()

            cleaned_text = clean(raw_text)

            st.subheader("Extracted Text")
            if cleaned_text:
                st.write(cleaned_text)
            else:
                st.error("No text could be extracted.")
                st.stop()

            # Emotion Detection
            st.subheader("Detected Emotions")
            try:
                emotions = detect_emotions(cleaned_text)
                for emo in emotions:
                    st.write(f"**{emo['label']}**: {emo['score']:.2f}")

                # Chart
                st.subheader("Emotion Confidence Chart")
                labels = [e['label'] for e in emotions]
                scores = [e['score'] for e in emotions]
                fig, ax = plt.subplots()
                ax.barh(labels, scores, color='skyblue')
                ax.invert_yaxis()
                ax.set_xlabel("Confidence")
                ax.set_title("Emotion Scores")
                st.pyplot(fig)
            except Exception as e:
                st.error(f"Emotion detection failed: {e}")
