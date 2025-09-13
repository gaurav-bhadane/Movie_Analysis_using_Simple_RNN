import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing import sequence
from tensorflow.keras.models import load_model
import streamlit as st

# Load word index and reverse lookup
word_index = imdb.get_word_index()
reverse_word_index = {value: key for (key, value) in word_index.items()}

# Load trained model
model = load_model("simplernn_imdb.h5")

# Decode review from tokens (optional, for debugging)
def decode_review(text):
    return ' '.join([reverse_word_index.get(i - 3, '?') for i in text])

# Preprocess raw text input
def preprocess_text(text):
    words = text.lower().split()
    encoded_review = [word_index.get(word, 2) for word in words]   # unknown = 2
    padded_review = sequence.pad_sequences([encoded_review], maxlen=500, dtype='int32')
    return padded_review

# Prediction function
def predict_sentiment(text):
    processed_text = preprocess_text(text)
    prediction = model.predict(processed_text, verbose=0)
    sentiment = "Positive" if prediction[0][0] > 0.5 else "Negative"
    return sentiment, prediction[0][0]

# Streamlit UI
st.title("🎬 IMDB Movie Review Sentiment Analysis")
st.write("Enter a movie review below to predict its sentiment (Positive/Negative).")

user_input = st.text_area("Movie Review", "Type your review here...")

if st.button("Classify"):
    sentiment, confidence = predict_sentiment(user_input)
    st.write(f"**Sentiment:** {sentiment}")
    st.write(f"**Confidence Score:** {confidence:.4f}")
else:
    st.info("Please enter a Movie Review above and click *Classify*.")
