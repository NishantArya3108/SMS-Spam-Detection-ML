"""Streamlit interface for the trained SMS Spam Detection model."""
from pathlib import Path
import joblib
import streamlit as st
from src_data import clean_text

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "best_model.joblib"

st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="centered")
st.title("📩 SMS Spam Detection")
st.caption("Classical Machine Learning | Applied Predictive Analytics")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

model = load_model()
if model is None:
    st.warning("The trained model is not available yet. First run: python train.py")
    st.stop()

st.write("Enter an SMS message below. The model will classify it as Spam or Legitimate (Ham).")
message = st.text_area(
    "SMS message",
    placeholder="Example: Congratulations! You have won a free prize. Call now...",
    height=150,
    max_chars=5000,
)

if st.button("Check Message", type="primary", use_container_width=True):
    cleaned_input = message.strip()
    if not cleaned_input:
        st.error("Please enter a message before clicking Check Message.")
    else:
        prediction = int(model.predict([cleaned_input])[0])
        if prediction == 1:
            st.error("🚨 SPAM MESSAGE")
            st.write("This message has been classified as spam.")
        else:
            st.success("✅ LEGITIMATE MESSAGE (HAM)")
            st.write("This message has been classified as legitimate.")
        if hasattr(model, "predict_proba"):
            confidence = float(model.predict_proba([cleaned_input])[0][prediction])
            st.metric("Model confidence", f"{confidence * 100:.1f}%")
        else:
            st.caption("Linear SVM does not provide calibrated probability; confidence is not displayed.")

with st.expander("About this project"):
    st.markdown("""
    - Dataset: UCI SMS Spam Collection
    - Feature extraction: TF-IDF
    - Models compared: Multinomial Naive Bayes, Logistic Regression and Linear SVM
    - Evaluation: Accuracy, Precision, Recall, F1-score and ROC-AUC
    - The best model is selected using test-set F1-score, with ROC-AUC and precision as tie-breakers.
    """)
