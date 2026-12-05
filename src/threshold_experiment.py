"""Tune the spam-decision threshold on a validation set."""
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
TEST_SIZE = 0.2
VAL_SIZE = 0.2
THRESHOLDS = (0.3, 0.4, 0.5, 0.6)
DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "processed" / "sms_spam.csv"


def load_data(path: Path) -> tuple[pd.Series, pd.Series]:
    """Load messages and labels, failing early with a clear error."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    missing = {"message", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    return df["message"], df["label"]


def split_data(X, y):
    """Return (subtrain, validation, test). The test set stays untouched here."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    X_sub, X_val, y_sub, y_val = train_test_split(
        X_train, y_train, test_size=VAL_SIZE, random_state=RANDOM_STATE, stratify=y_train
    )
    return (X_sub, y_sub), (X_val, y_val), (X_test, y_test)


def build_model() -> Pipeline:
    """Vectorizer + classifier in one object, so they can't get out of sync."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", max_features=5000)),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])


def evaluate_thresholds(y_true, spam_proba, thresholds) -> pd.DataFrame:
    """Score each threshold and return the results as a table."""
    rows = []
    for t in thresholds:
        y_pred = (spam_proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        rows.append({
            "threshold": t,
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0),
            "false_positives": fp,   # real messages wrongly marked spam (costly)
            "false_negatives": fn,   # spam that slipped through
        })
    return pd.DataFrame(rows)

def main() -> None:
    X, y = load_data(DATA_FILE)

    (X_sub, y_sub), (X_val, y_val), (X_test, y_test) = split_data(X, y)

    # STAGE 1: Train on training data only
    model = build_model()
    model.fit(X_sub, y_sub)

    # Compare thresholds using validation data
    val_proba = model.predict_proba(X_val)[:, 1]

    results = evaluate_thresholds(y_val, val_proba, THRESHOLDS)
    print("\nVALIDATION RESULTS")
    print(results.round(3).to_string(index=False))

    # STAGE 2: Retrain using training + validation data
    X_final_train = pd.concat([X_sub, X_val])
    y_final_train = pd.concat([y_sub, y_val])

    final_model = build_model()
    final_model.fit(X_final_train, y_final_train)

    # Final evaluation on untouched test data
    selected_threshold = 0.3
    test_proba = final_model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= selected_threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test, test_pred, labels=[0, 1]
    ).ravel()

    print("\nFINAL TEST RESULTS")
    print("Selected threshold:", selected_threshold)
    print("Precision:", round(precision_score(y_test, test_pred), 3))
    print("Recall:", round(recall_score(y_test, test_pred), 3))
    print("F1-score:", round(f1_score(y_test, test_pred), 3))
    print("True Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Positives:", tp)


if __name__ == "__main__":
    main()
