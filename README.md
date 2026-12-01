# SMS Spam Detection Using Classical Machine Learning

A complete Applied Predictive Analytics project that classifies SMS messages as **spam** or **ham (legitimate)** using TF-IDF and classical machine-learning algorithms.

## Features
- Downloads the UCI SMS Spam Collection dataset automatically.
- Cleans and validates dataset labels and messages.
- Compares Multinomial Naive Bayes, Logistic Regression and Linear SVM.
- Compares TF-IDF unigram `(1, 1)` and unigram + bigram `(1, 2)` settings.
- Normalizes message text and preserves useful spam signals such as numbers, currency symbols and URL markers.
- Analyzes frequent spam/ham terms and exports false-positive / false-negative examples.
- Reports Accuracy, Precision, Recall, F1-score and ROC-AUC.
- Saves the best model, model-comparison CSV, classification report, confusion matrix and ROC curve.
- Includes an interactive Streamlit web app.

## Requirements
- Python 3.10 or newer
- Internet connection for the first dataset download

## Setup (Windows)
Open Command Prompt or the VS Code terminal in this project folder.

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train and evaluate
```bash
python train.py
```

The first run downloads the dataset from the UCI Machine Learning Repository. The trained model and evaluation outputs are saved in `artifacts/`. Outputs include `model_comparison.csv`, `classification_report.txt`, `confusion_matrix.png`, `roc_curve.png`, `model_metrics_comparison.png`, `common_message_patterns.csv`, and `misclassified_messages.csv`.

## Run the application
After training completes:

```bash
streamlit run app.py
```

Open the local URL shown in the terminal (normally `http://localhost:8501`).

## Offline dataset option
If automatic download is blocked, download the UCI SMS Spam Collection dataset and place the extracted file named `SMSSpamCollection` inside the `data/` folder. Then run `python train.py` again.

## Project structure
```text
sms_spam_detection_project/
├── app.py
├── train.py
├── src_data.py
├── requirements.txt
├── README.md
├── data/
└── artifacts/
```

## Methodology
1. Load and validate the labelled SMS dataset.
2. Convert labels to binary values: ham = 0, spam = 1.
3. Split data into training and testing subsets using stratification.
4. Convert messages into TF-IDF feature vectors.
5. Train six experiments: three classifiers × two n-gram settings.
6. Compare models on the held-out test set.
7. Select the best model using spam-class F1-score, with ROC-AUC and precision as tie-breakers.
8. Save the model and evaluation outputs.
9. Use the saved pipeline in the Streamlit app.

## Important interpretation note
Accuracy alone can be misleading because the dataset contains more ham messages than spam messages. Review precision, recall, F1-score and the confusion matrix together. A false positive means a legitimate message was incorrectly marked as spam; a false negative means a spam message was missed.

## Limitations
This is an educational text-classification model trained on the UCI dataset. It may misclassify new slang, languages, short URLs, or messages unlike those in the training data. Do not treat its output as a guaranteed security decision.
