
import streamlit as st
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Airline Sentiment Prediction",
    page_icon="✈️",
    layout="centered"
)

# Load model only once
@st.cache_resource
def load_model():
    path = Path(__file__).parent / "airline_sentiment_stacking.pkl"
    return joblib.load(path)

model = load_model()

# UI Design
st.title("✈️ Airline Sentiment Prediction")
st.write("AI-powered customer review analysis using NLP and Stacking Classifier.")

st.divider()

st.subheader("Enter Customer Review")

user_text = st.text_area(
    "Write your airline experience:",
    placeholder="Example: The flight was amazing and the staff were helpful.",
    height=120
)

if st.button("Predict Sentiment", use_container_width=True):

    if user_text.strip():

        # Direct prediction using complete pipeline
        prediction = model.predict([user_text])[0]

        st.divider()
        st.subheader("Prediction Result")

        if prediction == "positive":
            st.success("😊 Positive Sentiment")

        elif prediction == "negative":
            st.error("😠 Negative Sentiment")

        else:
            st.warning("😐 Neutral Sentiment")

        # Display probabilities if supported
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba([user_text])[0]

            st.write("### Sentiment Confidence")

            for label, probability in zip(
                model.classes_, probabilities
            ):
                st.write(f"{label.capitalize()}: {probability*100:.2f}%")
                st.progress(float(probability))

    else:
        st.warning("Please enter a customer review.")

st.divider()

st.caption("NLP | TF-IDF | Stacking Classifier | Machine Learning")
