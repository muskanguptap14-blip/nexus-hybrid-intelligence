from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "sms_spam.csv"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "nexus_sms_pipeline.joblib"

THRESHOLD = 0.3


def build_pipeline():
    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                stop_words="english",
                max_features=5000,
                ngram_range=(1, 2),
            ),
        ),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])


def train_and_save():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    print("MODEL TRAINING STARTED")

    df = pd.read_csv(DATA_PATH)
    X = df["message"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    print("\nTraining completed.")

    predictions = pipeline.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    print("Model saved successfully:")
    print(MODEL_PATH)


def predict_message(message, pipeline, threshold=THRESHOLD):
    probabilities = pipeline.predict_proba([message])[0]
    spam_index = list(pipeline.classes_).index(1)
    spam_probability = float(probabilities[spam_index])

    label = "SPAM" if spam_probability >= threshold else "HAM"

    return {"label": label, "spam_probability": spam_probability}


if __name__ == "__main__":
    train_and_save()

    loaded_pipeline = joblib.load(MODEL_PATH)
    print("\nMODEL LOADED SUCCESSFULLY")

    test_message = "Congratulations! You won a free prize. Click here."
    result = predict_message(test_message, loaded_pipeline)

    print("\nNEXUS PREDICTION:")
    print(result)