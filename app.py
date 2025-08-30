import streamlit as st
import pickle

# Load model and vectorizer
with open("fake_news_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Streamlit App
st.set_page_config(page_title="Fake News Detection", page_icon="📰", layout="centered")

st.title("📰 Fake News Detection App")
st.write("Enter a news article or headline below, and the model will predict whether it’s **Fake** or **Real**.")

# User input
user_input = st.text_area("Paste news content here:")

if st.button("Check"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text before checking.")
    else:
        # Preprocess input
        input_vec = vectorizer.transform([user_input])
        prediction = model.predict(input_vec)[0]

        # Show result
        if prediction == 0:
            st.error("🚨 This news looks like **Fake News**")
        else:
            st.success("✅ This news looks like **Real News**")
