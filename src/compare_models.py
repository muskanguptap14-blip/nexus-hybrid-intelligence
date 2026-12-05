import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

project_root = Path(__file__).resolve().parent.parent
data_file = project_root / "data" / "processed" / "sms_spam.csv"

df = pd.read_csv(data_file)

X = df["message"]
y = df["label"]
print(y.value_counts())

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.25,
    random_state=42,
    stratify=y_train_full
)

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_val_tfidf = vectorizer.transform(X_val)
X_test_tfidf = vectorizer.transform(X_test)

lr_model = LogisticRegression(max_iter=1000, random_state=42)
nb_model = MultinomialNB()

models = {
    "Logistic Regression": lr_model,
    "Multinomial Naive Bayes": nb_model
}

for model_name, model in models.items():
    model.fit(X_train_tfidf, y_train)

    y_val_pred = model.predict(X_val_tfidf)
    y_test_pred = model.predict(X_test_tfidf)

    print(f"\n===== {model_name} =====")
    print("Validation accuracy:", accuracy_score(y_val, y_val_pred))
    print("Validation precision:", precision_score(y_val, y_val_pred))
    print("Validation recall:", recall_score(y_val, y_val_pred))
    print("Validation F1:", f1_score(y_val, y_val_pred))

    print("\nTest accuracy:", accuracy_score(y_test, y_test_pred))
    print("Test precision:", precision_score(y_test, y_test_pred))
    print("Test recall:", recall_score(y_test, y_test_pred))
    print("Test F1:", f1_score(y_test, y_test_pred))
    print("\nTest confusion matrix:")
    print(confusion_matrix(y_test, y_test_pred))
    print("\nTest classification report:")
    print(classification_report(y_test, y_test_pred))
