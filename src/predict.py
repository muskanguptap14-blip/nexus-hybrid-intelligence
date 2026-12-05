from pathlib import Path
import joblib

MODEL_FILE = Path(__file__).resolve().parent.parent / "models" / "nexus_spam_model.joblib"


def load_model(path=MODEL_FILE):
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    saved = joblib.load(path)
    return saved["model"], saved["threshold"]


def predict_message(message, model, threshold):
    probability = model.predict_proba([message])[0][1]
    label = "SPAM" if probability >= threshold else "HAM"
    return label, probability


def main():
    model, threshold = load_model()

    print("\n====== NEXUS SMS ANALYSER =====")
    message = input("\nEnter an SMS message: ").strip()

    if not message:
        print("Please enter a valid message.")
        return

    label, probability = predict_message(message, model, threshold)

    print("\n======== ANALYSIS RESULT =======")
    print(f"Message:          {message}")
    print(f"Prediction:       {label}")
    print(f"Spam probability: {probability:.2%}")
    print(f"Threshold:        {threshold}")


if __name__ == "__main__":
    main()