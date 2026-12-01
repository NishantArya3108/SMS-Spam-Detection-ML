# Official Project Specification

**Project name:** SMS Spam Detection Using Classical Machine Learning

**Objective / problem statement:** Automatically classify SMS messages as spam or legitimate messages.

**Dataset:** SMS Spam Collection — UCI Machine Learning Repository  
https://archive.ics.uci.edu/dataset/228/sms+spam+collection

**ML task:** Text Classification

**Recommended techniques:**
- Text cleaning and normalization
- TF-IDF feature extraction
- Feature engineering through unigram and bigram experiments
- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine (SVM)

**Evaluation metrics:**
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

**Research-paper extension:**
- Compare TF-IDF configurations and classifiers.
- Analyze common spam and legitimate-message patterns.
- Inspect false positives and false negatives.

**Reproducibility:** fixed random seed (42), stratified 80/20 train/test split, and model selection by spam-class F1-score with ROC-AUC and precision as tie-breakers.
