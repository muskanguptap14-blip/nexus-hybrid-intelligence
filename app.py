
import streamlit as st
import sys
import json
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from analyzer import investigate_message

HISTORY_PATH = (
    PROJECT_ROOT / "data" / "processed" / "investigation_history.json"
)

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="NEXUS | Message Intelligence",
    page_icon="🛡️",
    layout="wide"
)

# --------------------------------------------------
# DARK THEME
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #0b0f19;
    color: #e5e7eb;
}

section[data-testid="stSidebar"] {
    background-color: #111827;
}

h1, h2, h3 {
    color: #f9fafb;
}

p, label {
    color: #cbd5e1;
}

.stTextArea textarea {
    background-color: #111827;
    color: white;
    border: 1px solid #374151;
}

.stButton button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
}

.stButton button:hover {
    background-color: #1d4ed8;
    color: white;
}

.nexus-card {
    background-color: #111827;
    border: 1px solid #273449;
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 12px;
}

.small-text {
    color: #94a3b8;
    font-size: 13px;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HISTORY STORAGE
# --------------------------------------------------

def load_history():

    if not HISTORY_PATH.exists():
        return []

    try:
        with HISTORY_PATH.open("r", encoding="utf-8") as file:
            return json.load(file)

    except (json.JSONDecodeError, OSError):
        return []


def save_history(report):

    HISTORY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    history = load_history()

    # Store metadata only.
    # Do not store the original SMS text.
    record = {
        "timestamp": datetime.now().isoformat(
            timespec="seconds"
        ),
        "prediction": report["prediction"],
        "spam_probability": report["spam_probability"],
        "evidence_count": len(report["evidence"]),
        "relationship_count": report["relationship_count"]
    }

    history.append(record)

    with HISTORY_PATH.open("w", encoding="utf-8") as file:
        json.dump(history[-100:], file, indent=2)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("🛡️ NEXUS")

st.caption(
    "MESSAGE INTELLIGENCE & INVESTIGATION SYSTEM"
)

st.markdown("---")

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.title("NEXUS")

    st.markdown("### Navigation")

    st.write("🔍 Message Investigation")
    st.write("📊 Investigation History")

    st.markdown("---")

    st.markdown("### System Information")

    st.write("ML Engine: Local")
    st.write("Evidence Engine: Active")
    st.write("Threat Graph: Local JSON")
    st.write("Network Risk: Not calibrated")

    st.markdown("---")

    st.caption("NEXUS | Day 9 Build")


# --------------------------------------------------
# MESSAGE INPUT
# --------------------------------------------------

st.subheader("Investigate a message")

st.write(
    "Paste a suspicious SMS or message below. "
    "NEXUS will analyse its content."
)

message = st.text_area(
    "Message content",
    height=150,
    placeholder=(
        "Example: Your account is blocked. "
        "Verify your details immediately..."
    )
)

analyse = st.button(
    "🔍 Analyse Message",
    use_container_width=True
)


# --------------------------------------------------
# INVESTIGATION
# --------------------------------------------------

if analyse:

    if not message.strip():

        st.warning("Please enter a message first.")

    else:

        try:

            with st.spinner("Investigating message..."):

                report = investigate_message(message)

            save_history(report)

            st.success("Investigation completed.")

            # --------------------------------------
            # PREDICTION
            # --------------------------------------

            st.markdown("## Investigation Result")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Classification",
                    report["prediction"].upper()
                )

            with col2:

                st.metric(
                    "Spam Score",
                    f"{report['spam_probability'] * 100:.2f}%"
                )

            with col3:

                st.metric(
                    "Related Messages",
                    report["relationship_count"]
                )

            # --------------------------------------
            # EVIDENCE
            # --------------------------------------

            st.markdown("---")
            st.subheader("Evidence Detected")

            if report["evidence"]:

                for item in report["evidence"]:

                    with st.expander(
                        f"{item['type']} — {item['matched_text']}"
                    ):

                        st.write(item["explanation"])

            else:

                st.info("No configured evidence indicators detected.")

            # --------------------------------------
            # ENTITIES
            # --------------------------------------

            st.markdown("---")
            st.subheader("Extracted Entities")

            if report["entities"]:

                st.dataframe(
                    report["entities"],
                    use_container_width=True,
                    hide_index=True
                )

            else:

                st.info("No supported entities detected.")

            # --------------------------------------
            # RELATED MESSAGES
            # --------------------------------------

            st.markdown("---")
            st.subheader("Related Messages")

            st.caption(
                "These messages share one or more extracted "
                "entities with the submitted message."
            )

            if report["related_messages"]:

                for message_id in report["related_messages"][:20]:

                    st.write(f"• {message_id}")

            else:

                st.info("No related dataset messages found.")

            # --------------------------------------
            # NETWORK RISK
            # --------------------------------------

            st.markdown("---")
            st.subheader("Network Analysis")

            st.info(report["network_risk_note"])

            # --------------------------------------
            # SAFE ACTIONS
            # --------------------------------------

            st.markdown("---")
            st.subheader("Recommended Safe Actions")

            for action in report["safe_actions"]:

                st.write("✓", action)

            # --------------------------------------
            # LIMITATIONS
            # --------------------------------------

            with st.expander("Model limitations"):

                for limitation in report["limitations"]:

                    st.write("•", limitation)

        except Exception as error:

            st.error(
                "Investigation failed. "
                "Check the terminal for more details."
            )

            st.exception(error)


# --------------------------------------------------
# HISTORY
# --------------------------------------------------

st.markdown("---")

with st.expander("📊 Recent Investigation History"):

    history = load_history()

    if history:

        st.dataframe(
            history[::-1],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No investigation history yet.")
