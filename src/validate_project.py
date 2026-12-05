
from pathlib import Path
import json
import joblib

ROOT = Path(__file__).resolve().parent.parent

print("\n========== NEXUS VALIDATION ==========\n")

# 1. Check important files

required_files = [
    "app.py",
    "src/analyzer.py",
    "src/local_pipeline.py",
    "src/evidence_extractor.py",
    "src/threat_graph.py",
    "src/risk_simulator.py",
    "models/nexus_spam_model.joblib",
    "data/processed/sms_spam.csv",
    "data/processed/threat_graph.json",
]

print("1. FILE CHECK")

for file in required_files:
    path = ROOT / file

    if path.exists():
        print(f"[PASS] {file}")
    else:
        print(f"[FAIL] {file}")


# 2. Check saved model

print("\n2. MODEL CHECK")

model_path = ROOT / "models" / "nexus_spam_model.joblib"

if model_path.exists():
    try:
        model = joblib.load(model_path)

        print("[PASS] Model loaded")
        print("Model type:", type(model).__name__)
        print(
            "Supports predict:",
            hasattr(model, "predict")
        )
        print(
            "Supports predict_proba:",
            hasattr(model, "predict_proba")
        )

    except Exception as error:
        print("[FAIL] Model loading:", error)


# 3. Check threat graph

print("\n3. THREAT GRAPH CHECK")

graph_path = ROOT / "data" / "processed" / "threat_graph.json"

if graph_path.exists():
    try:
        with graph_path.open("r", encoding="utf-8") as file:
            graph = json.load(file)

        print("[PASS] JSON loaded")

        print("Nodes:", len(graph.get("nodes", [])))
        print("Edges:", len(graph.get("edges", [])))
        print(
            "Entity index entries:",
            len(graph.get("entity_index", {}))
        )

        # Verify graph structure
        valid = (
            isinstance(graph.get("nodes"), list)
            and isinstance(graph.get("edges"), list)
            and isinstance(graph.get("entity_index"), dict)
        )

        print(
            "[PASS] Graph structure"
            if valid else
            "[FAIL] Graph structure"
        )

        # Verify raw phone numbers are not stored
        raw_phone_found = False

        for node in graph.get("nodes", []):
            if node.get("type") == "phone":
                if not node.get("id", "").startswith("phone:"):
                    raw_phone_found = True

        print(
            "[PASS] Phone identifiers use expected format"
            if not raw_phone_found else
            "[CHECK] Unexpected phone identifier format"
        )

    except Exception as error:
        print("[FAIL] Graph validation:", error)


print("\n========== VALIDATION FINISHED ==========\n")
