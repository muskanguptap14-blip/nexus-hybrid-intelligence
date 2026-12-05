
"""
Investigation engine

Combines:
1. Saved ML pipeline
2. Evidence extraction
3. Entity extraction
4. Threat graph relationships

Network relationships are indicators, not proof.
"""

import json
import re
import sys
from pathlib import Path

import joblib

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "nexus_sms_pipeline.joblib"
GRAPH_PATH = PROJECT_ROOT / "data" / "processed" / "threat_graph.json"

# Keep this consistent with the threshold selected
# during your model evaluation.
SPAM_THRESHOLD = 0.30


# --------------------------------------------------
# IMPORT EXISTING ENTITY EXTRACTOR
# --------------------------------------------------

sys.path.insert(0, str(Path(__file__).resolve().parent))

from threat_graph import extract_entities


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

def load_model():
    """Load the saved machine-learning pipeline."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


# --------------------------------------------------
# LOAD THREAT GRAPH
# --------------------------------------------------

def load_graph():
    """Load the exported threat graph."""

    if not GRAPH_PATH.exists():
        raise FileNotFoundError(
            f"Threat graph not found: {GRAPH_PATH}"
        )

    with GRAPH_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


# --------------------------------------------------
# EVIDENCE EXTRACTION
# --------------------------------------------------

def extract_evidence(message):
    """
    Find suspicious indicators in a message.

    These indicators are not proof of fraud.
    """

    evidence = []

    patterns = [
        (
            "URL",
            r"(?:https?://|www\.)[^\s<>'\"]+",
            "Message contains a web link."
        ),
        (
            "Urgency",
            r"\b(urgent|immediately|act now|expire|"
            r"limited time|suspended|blocked)\b",
            "Message uses urgency or pressure."
        ),
        (
            "Credential request",
            r"\b(password|pin|otp|cvv|"
            r"verification code|login details)\b",
            "Message mentions sensitive credentials."
        ),
        (
            "Financial action",
            r"\b(payment|bank|transfer|refund|"
            r"claim|prize|lottery|account)\b",
            "Message mentions a financial or account action."
        ),
    ]

    for evidence_type, pattern, explanation in patterns:

        matches = re.finditer(
            pattern,
            message,
            re.IGNORECASE
        )

        for match in matches:

            evidence.append({
                "type": evidence_type,
                "matched_text": match.group(),
                "explanation": explanation
            })

    return evidence


# --------------------------------------------------
# ENTITY RELATIONSHIPS
# --------------------------------------------------

def investigate_entities(message, graph):
    """
    Extract entities from the new message.

    Find existing dataset messages that share
    those entities.
    """

    entities = extract_entities(message)

    entity_index = graph.get("entity_index", {})

    matched_entities = []
    related_messages = set()

    for entity in entities:

        entity_id = entity["id"]

        existing_messages = entity_index.get(
            entity_id,
            []
        )

        matched_entities.append({
            "type": entity["type"],
            "label": entity["label"],
            "matching_message_count": len(existing_messages)
        })

        related_messages.update(existing_messages)

    return {
        "entities": matched_entities,
        "related_messages": sorted(related_messages),
        "relationship_count": len(related_messages)
    }


# --------------------------------------------------
# MACHINE LEARNING PREDICTION
# --------------------------------------------------

def predict_message(model, message):
    """
    Run the saved sklearn pipeline.

    Assumes the saved artifact supports predict_proba
    and returns spam probability in class column 1.
    """

    if not hasattr(model, "predict_proba"):
        raise TypeError(
            "Saved model does not support predict_proba. "
            "Check your local_pipeline.py artifact."
        )

    probabilities = model.predict_proba([message])[0]

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            "The model does not contain spam class 1."
        )

    spam_probability = float(
        probabilities[classes.index(1)]
    )

    prediction = (
        "spam"
        if spam_probability >= SPAM_THRESHOLD
        else "ham"
    )

    return {
        "prediction": prediction,
        "spam_probability": spam_probability,
        "threshold": SPAM_THRESHOLD
    }


# --------------------------------------------------
# SAFE NEXT STEPS
# --------------------------------------------------

def get_safe_actions(prediction, evidence):

    if prediction == "spam":

        return [
            "Do not click links in the message.",
            "Do not share OTPs, passwords or PINs.",
            "Do not send money based on this message.",
            "Verify the sender using an official channel.",
            "Report or block the sender if appropriate."
        ]

    if evidence:

        return [
            "Check links before opening them.",
            "Do not share sensitive information.",
            "Verify unexpected financial requests independently."
        ]

    return [
        "No strong suspicious indicators were detected.",
        "Remain cautious with unexpected requests.",
        "Verify important requests independently."
    ]


# --------------------------------------------------
# MAIN INVESTIGATION ENGINE
# --------------------------------------------------

def investigate_message(message):
    """
    Run a complete NEXUS investigation.
    """

    if not isinstance(message, str) or not message.strip():
        raise ValueError(
            "Please provide a non-empty message."
        )

    model = load_model()
    graph = load_graph()

    # A. ML prediction
    prediction_result = predict_message(
        model,
        message
    )

    # B. Evidence extraction
    evidence = extract_evidence(message)

    # C. Entity relationships
    network_result = investigate_entities(
        message,
        graph
    )

    # D. Safe actions
    safe_actions = get_safe_actions(
        prediction_result["prediction"],
        evidence
    )

    # E. Final report
    report = {
        "product": "NEXUS",
        "prediction": prediction_result["prediction"],
        "spam_probability": round(
            prediction_result["spam_probability"], 4
        ),
        "threshold": prediction_result["threshold"],
        "evidence": evidence,
        "entities": network_result["entities"],
        "related_messages": network_result["related_messages"],
        "relationship_count": network_result["relationship_count"],
        "network_risk": None,
        "network_risk_note": (
            "Network relationships are shown as indicators. "
            "No calibrated network-risk score is currently available."
        ),
        "safe_actions": safe_actions,
        "limitations": [
            "ML output is based on the training dataset.",
            "Evidence indicators do not prove fraud.",
            "Shared entities do not prove coordinated activity.",
            "A low spam score does not guarantee safety."
        ]
    }

    return report


# --------------------------------------------------
# TERMINAL TEST
# --------------------------------------------------

if __name__ == "__main__":

    sample_message = (
        "URGENT! Your account is blocked. "
        "Verify your password immediately at "
        "https://example.com"
    )

    result = investigate_message(sample_message)

    print("\n========== NEXUS INVESTIGATION ==========\n")

    print("Prediction:", result["prediction"])

    print(
        "Spam probability:",
        result["spam_probability"]
    )

    print("\nEvidence:")

    for item in result["evidence"]:
        print(
            f"- {item['type']}: "
            f"{item['matched_text']}"
        )

    print("\nEntities:")

    for item in result["entities"]:
        print(
            f"- {item['type']}: {item['label']} "
            f"({item['matching_message_count']} matches)"
        )

    print("\nRelated messages:")

    for message_id in result["related_messages"][:10]:
        print("-", message_id)

    print("\nSafe actions:")

    for action in result["safe_actions"]:
        print("-", action)

    print("\n=========================================")
