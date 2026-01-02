import streamlit as st
import pickle

# Load model & vectorizer
model = pickle.load(open("naive_bayes_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.set_page_config(page_title="Spam Detection", layout="centered")

st.title("📧 Email Spam Detection (Naive Bayes)")
st.write("Enter a message to check whether it is **Spam** or **Not Spam**")

message = st.text_area("Enter message")

if st.button("Predict"):
    data = vectorizer.transform([message])
    prediction = model.predict(data)

    if prediction[0] == 1:
        st.error("🚨 Spam Message")
    else:
        st.success("✅ Not Spam")
