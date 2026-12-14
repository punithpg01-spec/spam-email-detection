
import streamlit as st
import joblib

# Load trained model and vectorizer
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.set_page_config(
    page_title="Spam Email Detector",
    page_icon="📧",
    layout="centered"
)

# Custom styling
st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.title {
    text-align: center;
    color: #1f3c88;
    font-size: 38px;
    font-weight: bold;
}
.subtitle {
    text-align: center;
    color: #555;
    font-size: 16px;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="title">📧 Spam Email Detector</p>',
            unsafe_allow_html=True)

st.markdown(
    '<p class="subtitle">An ML-powered application that identifies spam messages.</p>',
    unsafe_allow_html=True
)

st.divider()

st.subheader("Analyze Your Email")

email = st.text_area(
    "Enter your email message below:",
    placeholder="Example: Congratulations! You have won a free prize...",
    height=150
)

if st.button("🔍 Check Email", use_container_width=True):
    if email.strip():
        email_vectorized = vectorizer.transform([email])
        prediction = model.predict(email_vectorized)[0]

        st.divider()

        if prediction == "spam":
            st.error("⚠️ SPAM DETECTED")
            st.write("This message appears to be unwanted or promotional.")
        else:
            st.success("✅ NORMAL EMAIL")
            st.write("This message appears to be a normal email.")

    else:
        st.warning("Please enter an email message.")

st.divider()

st.caption("Built using Python, Scikit-learn, TF-IDF and Naive Bayes.")
