"""to train a machine learning model on the processed dataset"""
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# 1. Load project directory and dataset

project_root = Path(__file__).resolve().parent.parent
data_file = project_root / "data" / "processed" / "sms_spam.csv"

df = pd.read_csv(data_file)

# 2. Separate features and labels

X = df["message"]
y = df["label"]

# 3. Split dataset into training and testing sets

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Convert text into numerical features using TF-IDF

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 5. Train Logistic Regression model

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train_tfidf, y_train)

# 6. Make predictions

y_pred = model.predict(X_test_tfidf)
# Get probability of each message being spam

spam_probabilities = model.predict_proba(X_test_tfidf)[:, 1]

# 7. Evaluate model performance

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")

print("Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 8. Create a results dataframe ,because chatgpt said my recall is trashhhh
results = pd.DataFrame({
    "message": X_test,
    "actual": y_test,
    "predicted": y_pred,
    "spam_probability": spam_probabilities
})

# 9. Identify false negatives
# Actual spam (1), predicted legitimate (0)


false_negatives = results[
    (results["actual"] == 1) &
    (results["predicted"] == 0)
]

print("\n========== FALSE NEGATIVES ==========")

print(false_negatives.head(15).to_string(index=False))

print("\nTotal False Negatives:", len(false_negatives))

# 10. Identify false positives
# Actual legitimate (0), predicted spam (1)

false_positives = results[
    (results["actual"] == 0) &
    (results["predicted"] == 1)
]
print("\n========== FALSE NEGATIVE CONFIDENCE ==========")

print(
    false_negatives[
        ["message", "spam_probability"]
    ].sort_values(
        by="spam_probability",
        ascending=False
    ).to_string(index=False)
)

print("\n========== FALSE POSITIVES ==========")

print(false_positives.head(15).to_string(index=False))

print("\nTotal False Positives:", len(false_positives))

# 11. Training information

print("\n========== TRAINING INFORMATION ==========")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

print("\nModel training completed!")
