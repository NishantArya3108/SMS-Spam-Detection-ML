"""Train, compare, evaluate and save SMS spam classifiers and research analyses."""
from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src_data import load_dataset, clean_text

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)



def build_experiments():
    """Create six independent classifier and TF-IDF experiments."""

    experiments = {}

    classifier_factories = {
        "Naive Bayes": lambda: MultinomialNB(),
        "Logistic Regression": lambda: LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),
        "Linear SVM": lambda: LinearSVC(
            class_weight="balanced",
            random_state=42
        ),
    }

    tfidf_settings = [
        (1, 1),  # Unigrams
        (1, 2),  # Unigrams + Bigrams
    ]

    for ngram in tfidf_settings:
        for name, create_classifier in classifier_factories.items():

            key = f"{name} | TF-IDF {ngram[0]}-{ngram[1]}"

            # Create a NEW classifier for every experiment
            classifier = create_classifier()

            pipeline = Pipeline([
                ("tfidf", TfidfVectorizer(
                    preprocessor=clean_text,
                    lowercase=False,
                    ngram_range=ngram,
                    min_df=2,
                    max_df=0.98,
                    max_features=30000,
                    sublinear_tf=True,
                )),
                ("classifier", classifier),
            ])

            experiments[key] = pipeline

    return experiments



def get_scores(model, X):
    """Continuous decision scores are valid for ROC-AUC for both SVM and probabilistic models."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def save_pattern_analysis(train_messages, train_labels):
    """Extract frequent terms in spam/ham training messages (no test-set leakage)."""
    vectorizer = CountVectorizer(
        preprocessor=clean_text, lowercase=False, stop_words="english",
        ngram_range=(1, 2), min_df=2, max_features=5000
    )
    matrix = vectorizer.fit_transform(train_messages)
    terms = vectorizer.get_feature_names_out()
    labels = pd.Series(train_labels).reset_index(drop=True)
    rows = []
    for class_value, class_name in [(1, "Spam"), (0, "Ham")]:
        sums = matrix[labels.to_numpy() == class_value].sum(axis=0).A1
        for idx in sums.argsort()[::-1][:20]:
            rows.append({"class": class_name, "term": terms[idx], "count": int(sums[idx])})
    pd.DataFrame(rows).to_csv(ARTIFACTS / "common_message_patterns.csv", index=False)


def main():
    print("Loading UCI SMS Spam Collection...")
    df = load_dataset(download=True)
    X = df["message"]
    y = (df["label"] == "spam").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    results, fitted = [], {}
    for name, model in build_experiments().items():
        print(f"Training: {name}")
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        scores = get_scores(model, X_test)
        results.append({
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1_score": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, scores),
        })
        fitted[name] = model

    results_df = pd.DataFrame(results).sort_values(
        ["f1_score", "roc_auc", "precision"], ascending=False
    ).reset_index(drop=True)
    results_df.to_csv(ARTIFACTS / "model_comparison.csv", index=False)

    best_name = results_df.loc[0, "model"]
    best_model = fitted[best_name]
    joblib.dump(best_model, ARTIFACTS / "best_model.joblib")

    best_predictions = best_model.predict(X_test)
    best_scores = get_scores(best_model, X_test)
    report = classification_report(
        y_test, best_predictions, target_names=["Ham", "Spam"], zero_division=0
    )
    (ARTIFACTS / "classification_report.txt").write_text(report, encoding="utf-8")

    # Save false positives and false negatives for research-paper error analysis.
    error_rows = []
    for original, actual, predicted in zip(X_test, y_test, best_predictions):
        if actual != predicted:
            error_rows.append({
                "message": original,
                "actual": "Spam" if actual == 1 else "Ham",
                "predicted": "Spam" if predicted == 1 else "Ham",
                "error_type": "False Positive" if actual == 0 else "False Negative",
            })
    pd.DataFrame(
        error_rows, columns=["message", "actual", "predicted", "error_type"]
    ).to_csv(ARTIFACTS / "misclassified_messages.csv", index=False)

    save_pattern_analysis(X_train, y_train)

    metadata = {
        "project": "SMS Spam Detection Using Classical Machine Learning",
        "dataset": "UCI SMS Spam Collection",
        "dataset_rows_after_deduplication": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "spam_count": int((y == 1).sum()),
        "ham_count": int((y == 0).sum()),
        "best_model": best_name,
        "positive_class": "spam",
        "random_state": 42,
        "test_size": 0.20,
    }
    (ARTIFACTS / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    cm = confusion_matrix(y_test, best_predictions, labels=[0, 1])
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Ham", "Spam"], yticklabels=["Ham", "Spam"])
    plt.xlabel("Predicted label")
    plt.ylabel("Actual label")
    plt.title(f"Confusion Matrix — {best_name}")
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "confusion_matrix.png", dpi=160)
    plt.close()

    fpr, tpr, _ = roc_curve(y_test, best_scores)
    auc_value = roc_auc_score(y_test, best_scores)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc_value:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve — {best_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "roc_curve.png", dpi=160)
    plt.close()

    # Metric comparison plot.
    metric_cols = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    ax = results_df.set_index("model")[metric_cols].plot(
        kind="bar", figsize=(12, 6), ylim=(0, 1.05)
    )
    ax.set_ylabel("Score")
    ax.set_title("Model and TF-IDF Configuration Comparison")
    ax.legend(loc="lower right")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(ARTIFACTS / "model_metrics_comparison.png", dpi=160)
    plt.close()

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nBest model: {best_name}")
    print(f"Research outputs saved in: {ARTIFACTS}")


if __name__ == "__main__":
    main()
