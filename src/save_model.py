
from pathlib import Path
import joblib
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split


# 1. Project settings
RANDOM_STATE = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.2
THRESHOLD = 0.3

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "processed" / "sms_spam.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_FILE = MODEL_DIR / "nexus_spam_model.joblib"


# 2. Load dataset
def load_data():
    df = pd.read_csv(DATA_FILE)

    X = df["message"]
    y = df["label"]

    return X, y


# 3. Split dataset
def split_data(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_sub, X_val, y_sub, y_val = train_test_split(
        X_train,
        y_train,
        test_size=VAL_SIZE,
        random_state=RANDOM_STATE,
        stratify=y_train
    )

    return X_sub, X_val, y_val


# 4. Build ML pipeline
def build_model():
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_features=5000
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        ))
    ])

    return model


# 5. Train and save final model
def main():
    X, y = load_data()

    X_sub, X_val, y_val = split_data(X, y)

    # Combine training and validation data
    X_final_train = pd.concat([X_sub, X_val])
    y_final_train = pd.concat([
        y.iloc[X_sub.index],
        y.iloc[X_val.index]
    ])

    # Build and train final pipeline
    model = build_model()
    model.fit(X_final_train, y_final_train)

    # Create models folder if it doesn't exist
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Save model and threshold together
    joblib.dump(
        {
            "model": model,
            "threshold": THRESHOLD
        },
        MODEL_FILE
    )

    print("NEXUS model saved successfully!")
    print("Saved location:", MODEL_FILE)
    print("Selected threshold:", THRESHOLD)


if __name__ == "__main__":
    main()
