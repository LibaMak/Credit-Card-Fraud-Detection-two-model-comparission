---
title: Credit Card Fraud Detection Comparison
emoji: 🛡️
colorFrom: blue
colorTo: red
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
---

# Credit Card Fraud Detection — Paper A vs Paper B API

Compares two IEEE Access credit card fraud detection models side-by-side on CPU:

- **Model A** (`LibaMaknojia/ccfd-paper-a`): Best validation-F1 classical model from **Jemai et al., *IEEE Access* (2024)** — `RandomForestClassifier(n_estimators=5, max_samples=0.2, max_features=0.3, max_depth=3)` trained on SMOTE-resampled data.
- **Model B** (`LibaMaknojia/ccfd-paper-b`): Deep learning stacking ensemble from **Mienye & Sun, *IEEE Access* (2023)** — PyTorch `LSTM(64)` + `GRU(64)` base learners with an `MLP(16,)` meta-learner trained on SMOTE-ENN resampled data.

## Endpoints
- **`/predict`** (`POST` / `gradio_client` `api_name="/predict"`): Accepts a JSON string containing 30 raw unscaled transaction features `[Time, V1..V28, Amount]`, applies the saved `StandardScaler` on `Time` and `Amount`, and returns:
  ```json
  {
    "model_a": {
      "name": "Paper A — RandomForest (SMOTE)",
      "fraud_probability": 0.912345,
      "label": "Fraud",
      "prediction": 1,
      "inference_ms": 1.2345
    },
    "model_b": {
      "name": "Paper B — LSTM+GRU Stacking (SMOTE-ENN)",
      "fraud_probability": 0.987654,
      "label": "Fraud",
      "prediction": 1,
      "inference_ms": 3.4567,
      "base_probabilities": {
        "lstm": 0.981234,
        "gru": 0.991234
      }
    }
  }
  ```
- **`/samples`** (`gradio_client` `api_name="/samples"`): Returns 20 fraud and 20 normal raw transactions from the **untouched test split only** (`sample_transactions.json`; no training data is stored in this Space).

## Dataset
- Kaggle — ULB Machine Learning Group (`mlg-ulb/creditcardfraud`).
