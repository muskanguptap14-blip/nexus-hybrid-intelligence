# NEXUS: Message Intelligence and Investigation System

NEXUS is a local Streamlit app that investigates suspicious SMS messages. It scores a message with a machine learning model, shows the warning signs it found, and links it to dataset messages that share the same domain, phone number or brand.

## Features

- **Spam classification:** TF-IDF (unigrams and bigrams) with Logistic Regression, flagging spam at a score of 0.30 or higher.
- **Evidence detection:** links, urgency, credential mentions and financial or account wording.
- **Entity extraction:** URL and email domains, phone numbers and selected brand names.
- **Related messages:** a threat graph of messages that share an entity.
- **Safe actions:** suggested next steps for the reader.
- **History:** the last 100 results, saved without the message text.

## How it works

```
message ─┬─> TF-IDF + Logistic Regression ──> spam score
         ├─> pattern rules ─────────────────> evidence
         └─> entity extraction ─> threat graph ─> related messages
                                        │
                            investigation report (Streamlit)
```

## Results

The model was trained on 80% of 5,572 messages (747 spam) and tested on the other 1,115, using a stratified split with random seed 42.

| Metric (threshold 0.30) | Score |
| --- | --- |
| Accuracy | 98.0% |
| Spam precision | 97.0% |
| Spam recall | 87.9% |
| Spam F1 | 92.3% |

Of the test messages, 4 legitimate ones were flagged as spam and 18 spam messages were missed. The data contains 403 duplicate rows that were not removed, so these scores may be optimistic.

## Getting started

```bash
git clone https://github.com/muskanguptap14-blip/nexus-hybrid-intelligence.git
cd nexus-hybrid-intelligence
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux
pip install streamlit scikit-learn pandas joblib
streamlit run app.py
```

If the saved model fails to load because of a library version difference, retrain it:

```bash
python src/local_pipeline.py
```

To rebuild the threat graph:

```bash
python src/threat_graph.py
```

## Project structure

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit interface |
| `src/analyzer.py` | Combines the model, evidence rules and threat graph |
| `src/local_pipeline.py` | Trains and saves the model used by the app |
| `src/threat_graph.py` | Extracts entities and builds the graph |
| `src/evidence_extractor.py` | Standalone evidence rules with text positions (not yet used by the app) |
| `src/risk_simulator.py` | Risk propagation simulation on sample data (not yet used by the app) |
| `src/compare_models.py` | Compares Logistic Regression and Naive Bayes |
| `src/threshold_experiment.py` | Tests decision thresholds |
| `data/` | Raw and processed data |
| `models/` | Saved models |

## Dataset

[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (UCI Machine Learning Repository).

## Limitations

- The model only knows the patterns in its training data.
- Warning signs do not prove fraud, and a low score does not guarantee safety.
- Shared entities do not prove coordinated activity.
- There is no calibrated network risk score yet.

## Roadmap

- Connect the evidence extractor and risk simulator to the app.
- Remove duplicate messages and re-evaluate.
- Add `requirements.txt` and automated tests.
