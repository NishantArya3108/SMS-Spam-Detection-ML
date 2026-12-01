"""SMS Spam Detection app with prediction and research analytics pages."""
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from src_data import clean_text  # Must match the function used when training the saved pipeline.

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "best_model.joblib"

st.set_page_config(page_title="SMS Spam Detection | Research Lab", page_icon="📩", layout="wide")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

@st.cache_data
def load_csv(filename):
    path = ARTIFACTS / filename
    return pd.read_csv(path) if path.exists() else pd.DataFrame()

@st.cache_data
def load_json(filename):
    path = ARTIFACTS / filename
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

model = load_model()
meta = load_json("metadata.json")
comparison = load_csv("model_comparison.csv")
patterns = load_csv("common_message_patterns.csv")
errors = load_csv("misclassified_messages.csv")

st.sidebar.title("📩 SMS Spam Detection")
page = st.sidebar.radio("Navigate", ["SMS Classifier", "Research Dashboard", "Error Analysis", "About"])

if page == "SMS Classifier":
    st.title("📩 SMS Spam Detection")
    st.caption("Classical Machine Learning | Applied Predictive Analytics")
    st.write("Enter an SMS message to classify it as Spam or Legitimate (Ham).")
    if model is None:
        st.error("Trained model not found. Run `python train.py` from the project folder first.")
        st.stop()
    message = st.text_area("SMS message", placeholder="Example: Congratulations! You have won a free prize. Call now...", height=160, max_chars=5000)
    if st.button("Check Message", type="primary", use_container_width=True):
        if not message.strip():
            st.warning("Please enter a message before checking.")
        else:
            prediction = int(model.predict([message.strip()])[0])
            if prediction == 1:
                st.error("🚨 SPAM MESSAGE")
                st.write("The model classified this message as spam.")
            else:
                st.success("✅ LEGITIMATE MESSAGE (HAM)")
                st.write("The model classified this message as legitimate.")
            if hasattr(model, "predict_proba"):
                confidence = float(model.predict_proba([message.strip()])[0][prediction])
                st.metric("Model confidence", f"{confidence * 100:.1f}%")
            else:
                st.caption("Linear SVM does not provide calibrated probabilities; no confidence percentage is displayed.")

elif page == "Research Dashboard":
    st.title("Research Dashboard")
    st.caption("Experimental results from the held-out test set")
    best = str(meta.get("best_model", "Linear SVM | TF-IDF 1-1"))
    best_row = comparison[comparison["model"] == best] if not comparison.empty else pd.DataFrame()
    if best_row.empty:
        st.warning("Model comparison results are missing. Run `python train.py` to regenerate artifacts.")
    else:
        r = best_row.iloc[0]
        st.subheader("Best Model Performance")
        col1, col2, col3 = st.columns(3)
        col1.metric("Accuracy", f"{r['accuracy'] * 100:.2f}%")
        col2.metric("Precision", f"{r['precision'] * 100:.2f}%")
        col3.metric("Recall", f"{r['recall'] * 100:.2f}%")
        col4, col5 = st.columns(2)
        col4.metric("F1-score", f"{r['f1_score'] * 100:.2f}%")
        col5.metric("ROC-AUC", f"{r['roc_auc'] * 100:.2f}%")
       
        st.info(f"Selected model: **{best}**. Selection is based primarily on F1-score, with ROC-AUC and precision as tie-breakers.")
    st.subheader("Dataset overview")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Total Messages", f"{meta.get('dataset_rows_after_deduplication', 0):,}")
    d2.metric("Training rows", f"{meta.get('train_rows', 0):,}")
    d3.metric("Test rows", f"{meta.get('test_rows', 0):,}")
    d4.metric("Spam messages", f"{meta.get('spam_count', 0):,}")
    st.write(f"Ham messages: **{meta.get('ham_count', 0):,}**. The dataset is imbalanced: legitimate messages are more frequent than spam.")
    st.subheader("Comparison of all six experiments")
    if not comparison.empty:
        display = comparison.copy()
        for col in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
            display[col] = (display[col] * 100).round(2)
        st.dataframe(display.rename(columns={
            "model":"Model configuration", "accuracy":"Accuracy (%)",
            "precision":"Precision (%)", "recall":"Recall (%)",
            "f1_score":"F1-score (%)", "roc_auc":"ROC-AUC (%)"
        }), use_container_width=True, hide_index=True)
        metric_cols = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
        fig, ax = plt.subplots(figsize=(12, 5))
        comparison.set_index("model")[metric_cols].plot(kind="bar", ax=ax)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_xlabel("")
        ax.set_title("Model and TF-IDF configuration comparison")
        ax.tick_params(axis="x", rotation=25)
        ax.legend(loc="lower right")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Confusion matrix")
        p = ARTIFACTS / "confusion_matrix.png"
        if p.exists(): st.image(str(p), use_container_width=True)
        else: st.warning("confusion_matrix.png not found.")
    with col2:
        st.subheader("ROC curve")
        p = ARTIFACTS / "roc_curve.png"
        if p.exists(): st.image(str(p), use_container_width=True)
        else: st.warning("roc_curve.png not found.")
    st.subheader("Common message patterns")
    if not patterns.empty and {"class", "term", "count"}.issubset(patterns.columns):
        cls = st.selectbox("Message class", sorted(patterns["class"].dropna().unique()))
        subset = patterns[patterns["class"] == cls].sort_values("count", ascending=False).head(15)
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.barh(subset["term"][::-1], subset["count"][::-1])
        ax.set_xlabel("Term frequency in training messages")
        ax.set_title(f"Frequent terms — {cls}")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.warning("Pattern analysis file is missing or has an unexpected format.")

elif page == "Error Analysis":
    st.title("False-positive and false-negative analysis")
    st.caption("Examples where the selected model disagreed with the test-set label.")
    if errors.empty:
        st.info("No error-analysis file found.")
    else:
        fp = int((errors["error_type"] == "False Positive").sum())
        fn = int((errors["error_type"] == "False Negative").sum())
        a, b, c = st.columns(3)
        a.metric("Total misclassified", len(errors))
        b.metric("False positives", fp)
        c.metric("False negatives", fn)
        selected = st.multiselect("Filter error type", ["False Positive", "False Negative"], default=["False Positive", "False Negative"])
        filtered = errors[errors["error_type"].isin(selected)]
        st.dataframe(filtered, use_container_width=True, hide_index=True)
        st.markdown("**Interpretation:** False positives are legitimate messages flagged as spam. False negatives are spam messages missed by the classifier. Review examples before drawing conclusions about general behaviour.")

else:
    st.title("About this project")
    st.markdown("""
    **Project:** SMS Spam Detection Using Classical Machine Learning

    **Objective:** Automatically classify SMS messages as spam or legitimate (ham).

    **Dataset:** UCI SMS Spam Collection (deduplicated before splitting in this implementation).

    **Text representation:** TF-IDF with unigram and unigram-plus-bigram settings.

    **Classifiers:** Multinomial Naive Bayes, Logistic Regression and Linear SVM.

    **Evaluation:** Accuracy, precision, recall, F1-score and ROC-AUC.

    **Reproducibility:** 80/20 stratified train-test split with random state 42.
    """)
    st.caption("The dashboard reads saved outputs from the project's artifacts/ folder. Keep those files alongside app.py.")
