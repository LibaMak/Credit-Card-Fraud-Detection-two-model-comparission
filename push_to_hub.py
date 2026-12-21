"""Upload best Paper A model and Paper B stacking ensemble to Hugging Face Hub.

Also generates hf_space/sample_transactions.json containing 20 fraud and 20 normal
RAW (unscaled) rows from the untouched TEST split only (never training data).

Authentication: uses the logged-in Hugging Face CLI session only.
No tokens or passwords are hard-coded or printed.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from huggingface_hub import HfApi
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import prepare_or_load_splits

HF_NAMESPACE = "LibaMaknojia"
REPO_A = f"{HF_NAMESPACE}/ccfd-paper-a"
REPO_B = f"{HF_NAMESPACE}/ccfd-paper-b"

PAPER_A_DIR = PROJECT_ROOT / "models" / "paper_a"
PAPER_B_DIR = PROJECT_ROOT / "models" / "paper_b"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.joblib"
MODELS_PY_PATH = PROJECT_ROOT / "src" / "models.py"
METRICS_CSV = PROJECT_ROOT / "results" / "metrics.csv"
SAMPLE_JSON = PROJECT_ROOT / "hf_space" / "sample_transactions.json"
RUN_CONFIG_PATH = PAPER_B_DIR / "run_config.json"

SCALE_COLS = ["Time", "Amount"]
MODEL_LABELS = {"gnb": "GaussianNB", "rf": "RandomForest", "xgb": "XGBoost"}
STRAT_LABELS = {"ros": "ROS", "rus": "RUS", "smote": "SMOTE"}


def select_best_paper_a(
    X_val: np.ndarray, y_val: np.ndarray
) -> tuple[str, str, Path, dict[str, float]]:
    """Select the Paper A model with the highest F1 score on the validation split."""
    print("[push] Selecting best Paper A model on validation split (F1) ...", flush=True)
    candidates: list[tuple[float, str, str, Path, dict[str, float]]] = []
    for m_key in ("gnb", "rf", "xgb"):
        for s_key in ("ros", "rus", "smote"):
            model_path = PAPER_A_DIR / f"paper_a_{m_key}_{s_key}.joblib"
            clf = joblib.load(model_path)
            prob = clf.predict_proba(X_val)[:, 1]
            pred = (prob >= 0.5).astype(np.int64)
            f1 = float(f1_score(y_val, pred, zero_division=0))
            val_metrics = {
                "val_f1": f1,
                "val_precision": float(precision_score(y_val, pred, zero_division=0)),
                "val_recall": float(recall_score(y_val, pred, zero_division=0)),
                "val_roc_auc": float(roc_auc_score(y_val, prob)),
            }
            rec_id = f"PaperA_{MODEL_LABELS[m_key]}_{STRAT_LABELS[s_key]}"
            candidates.append((f1, rec_id, f"{MODEL_LABELS[m_key]} ({STRAT_LABELS[s_key]})", model_path, val_metrics))

    candidates.sort(key=lambda x: x[0], reverse=True)
    for f1, rec_id, _, _, vm in candidates:
        print(
            f"  {rec_id:<28} val_F1={f1:.4f} val_Prec={vm['val_precision']:.4f} "
            f"val_Rec={vm['val_recall']:.4f} val_AUC={vm['val_roc_auc']:.4f}",
            flush=True,
        )
    _, best_id, best_label, best_path, best_vm = candidates[0]
    print(f"[push] Winner: {best_id} ({best_path.name}, val_F1={best_vm['val_f1']:.4f})", flush=True)
    return best_id, best_label, best_path, best_vm


def build_sample_transactions(
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str],
    scaler: Any,
    n_each: int = 20,
) -> Path:
    """Save 20 fraud + 20 normal RAW (unscaled) TEST-split rows for the Space."""
    rng = np.random.default_rng(42)
    scale_indices = [feature_names.index(c) for c in SCALE_COLS]

    fraud_idx = rng.choice(np.where(y_test == 1)[0], size=n_each, replace=False)
    normal_idx = rng.choice(np.where(y_test == 0)[0], size=n_each, replace=False)

    def _pack(indices: np.ndarray, label_int: int, prefix: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        subset = X_test[indices].copy().astype(np.float64)
        # Inverse-transform Time and Amount back to original raw scale so /predict scales once.
        subset[:, scale_indices] = scaler.inverse_transform(subset[:, scale_indices])
        # Clip tiny float32 rounding negatives on Time/Amount to 0.0.
        for col_i in scale_indices:
            subset[:, col_i] = np.maximum(subset[:, col_i], 0.0)
        for k, raw_idx in enumerate(indices):
            feats = [round(float(v), 6) for v in subset[k]]
            rows.append(
                {
                    "id": f"{prefix}_{k + 1:02d}",
                    "test_row_index": int(raw_idx),
                    "true_label": label_int,
                    "time": feats[scale_indices[0]],
                    "amount": feats[scale_indices[1]],
                    "features": feats,
                }
            )
        return rows

    payload = {
        "source": "test_split_only",
        "feature_names": feature_names,
        "count_fraud": n_each,
        "count_normal": n_each,
        "fraud": _pack(fraud_idx, 1, "fraud"),
        "normal": _pack(normal_idx, 0, "normal"),
    }

    SAMPLE_JSON.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Sanity check raw ranges
    all_amounts = [r["amount"] for r in payload["fraud"] + payload["normal"]]
    all_times = [r["time"] for r in payload["fraud"] + payload["normal"]]
    print(
        f"[push] Saved {SAMPLE_JSON} ({n_each} fraud + {n_each} normal test rows) | "
        f"Amount range=[{min(all_amounts):.2f}, {max(all_amounts):.2f}], "
        f"Time range=[{min(all_times):.1f}, {max(all_times):.1f}]",
        flush=True,
    )
    return SAMPLE_JSON


def _fmt_gpu(val: Any) -> str:
    if pd.isna(val):
        return "N/A (CPU-only)"
    return f"{float(val):.4f} ms/sample"


def _build_card_a(
    model_id: str,
    model_label: str,
    val_metrics: dict[str, float],
    row: pd.Series,
) -> str:
    return f"""---
license: mit
library_name: scikit-learn
tags:
- tabular-classification
- fraud-detection
- imbalanced-learning
- credit-card-fraud
- smote
datasets:
- mlg-ulb/creditcardfraud
metrics:
- f1
- precision
- recall
- roc_auc
---

# Credit Card Fraud Detection — Paper A ({model_label})

Reproducible implementation of the best validation-F1 model from **Jemai et al., *IEEE Access* (2024)** on the European Credit Card Fraud dataset.

## Paper Citation
- **Paper A**: Jemai et al., *IEEE Access*, 2024 (classical ML models with ROS, RUS, and SMOTE on credit card fraud detection).

## Dataset
- **Source**: Kaggle — ULB Machine Learning Group (`mlg-ulb/creditcardfraud`), 284,807 transactions (`Time`, `V1..V28`, `Amount`, `Class`), 492 frauds (`0.1727%`).
- **Split protocol**: Stratified 70% train / 15% validation / 15% test (`random_state=42`).
- **Preprocessing**: `StandardScaler` fit on the **training split only**, applied to `Time` (index 0) and `Amount` (index 29). SMOTE applied strictly to the training split (never validation or test).

## Model Selection & Architecture
- Selected among all 9 Paper A models (`GaussianNB`, `RandomForest`, `XGBoost` × `ROS`, `RUS`, `SMOTE`) by **highest F1 on the validation split** (`val_F1 = {val_metrics['val_f1']:.4f}`, `val_ROC-AUC = {val_metrics['val_roc_auc']:.4f}`).
- Estimator: `RandomForestClassifier(n_estimators=5, max_samples=0.2, max_features=0.3, max_depth=3, random_state=42)` trained on SMOTE-resampled training data.

## Test Metrics (untouched 15% test set: 42,722 rows, 74 fraud, threshold = 0.5)
| Metric | Value |
|---|---:|
| Precision | {float(row['precision']):.4f} |
| Recall (Sensitivity) | {float(row['recall']):.4f} |
| F1 Score | {float(row['f1']):.4f} |
| Specificity | {float(row['specificity']):.4f} |
| ROC-AUC | {float(row['roc_auc']):.4f} |
| PR-AUC | {float(row['pr_auc']):.4f} |
| Accuracy | {float(row['accuracy']):.4f} |
| Inference (CPU) | {float(row['inference_ms_cpu']):.4f} ms/sample |
| Inference (GPU) | {_fmt_gpu(row['inference_ms_gpu'])} |
| Model Size | {float(row['model_size_mb']):.4f} MB |

## Files
- `model.joblib` — trained scikit-learn classifier (`{model_id}`)
- `scaler.joblib` — `StandardScaler` fit on train `Time` and `Amount`
- `model_info.json` — metadata, feature order, scaling indices, and test metrics

## Limitations
- **Very shallow ensemble** (`n_estimators=5`, `max_depth=3`, `max_samples=0.2`, `max_features=0.3`) matching the paper constrains precision on real-world `0.173%` fraud prevalence (`230` false positives vs `62` true positives on the test split).
- Accuracy (`{float(row['accuracy']):.4f}`) is misleading under severe class imbalance; prioritize PR-AUC, Recall, Precision, and F1.
- Trained on PCA-anonymized features from two days of European card transactions (September 2013); performance may drift on modern or cross-region payment streams.
"""


def _build_card_b(
    row_se: pd.Series,
    row_raw: pd.Series,
    run_cfg: dict[str, Any],
) -> str:
    n_folds = run_cfg.get("n_folds", 10)
    epochs = run_cfg.get("epochs", 10)
    return f"""---
license: mit
library_name: pytorch
tags:
- tabular-classification
- fraud-detection
- deep-learning
- stacking-ensemble
- lstm
- gru
- smote-enn
datasets:
- mlg-ulb/creditcardfraud
metrics:
- f1
- precision
- recall
- roc_auc
---

# Credit Card Fraud Detection — Paper B (LSTM + GRU Stacking Ensemble, SMOTE-ENN)

Reproducible PyTorch implementation of the proposed stacking ensemble from **Mienye & Sun, *IEEE Access* (2023)** on the European Credit Card Fraud dataset.

## Paper Citation
- **Paper B**: Mienye & Sun, *IEEE Access*, 2023 (deep learning stacking ensemble with LSTM/GRU base learners, MLP meta-learner, and SMOTE-ENN resampling).

## Dataset
- **Source**: Kaggle — ULB Machine Learning Group (`mlg-ulb/creditcardfraud`), 284,807 transactions (`Time`, `V1..V28`, `Amount`, `Class`), 492 frauds (`0.1727%`).
- **Split protocol**: Stratified 70% train / 15% validation / 15% test (`random_state=42`).
- **Preprocessing**: `StandardScaler` fit on the **training split only**, applied to `Time` (index 0) and `Amount` (index 29). `SMOTEENN(smote=SMOTE(random_state=42), enn=EditedNearestNeighbours(sampling_strategy="all", n_neighbors=3))` applied strictly to the training split (`198,688` legit / `199,020` fraud; 332 noisy majority points removed).

## Architecture & Training
- **Sequence framing**: Each row's 30 features (`Time, V1..V28, Amount`) are shaped as `(seq_len=30, input_size=1)`.
- **Base learners (PyTorch)**: Single-layer `nn.LSTM(1, 64)` and `nn.GRU(1, 64)` -> last timestep -> `nn.Linear(64, 1)` -> `nn.Sigmoid()`. Trained with `Adam(lr=1e-3)`, `BCELoss`, `batch_size=512`, `{epochs}` epochs on CUDA (`{run_cfg.get('device_name', 'CUDA')}`).
- **Stacking protocol**: `{n_folds}`-fold `StratifiedKFold` out-of-fold probabilities from LSTM and GRU train the meta-learner `MLPClassifier(hidden_layer_sizes=(16,), max_iter=500)`. Final LSTM and GRU models are retrained once on the full SMOTE-ENN training set.

## Test Metrics (untouched 15% test set: 42,722 rows, 74 fraud, threshold = 0.5)
| Metric | SMOTE-ENN Stack (Deployed) | Raw Stack (Reference) | Paper B Reported (SMOTE-ENN) |
|---|---:|---:|---:|
| Precision | {float(row_se['precision']):.4f} | {float(row_raw['precision']):.4f} | — |
| Recall (Sensitivity) | {float(row_se['recall']):.4f} | {float(row_raw['recall']):.4f} | 1.0000 |
| F1 Score | {float(row_se['f1']):.4f} | {float(row_raw['f1']):.4f} | — |
| Specificity | {float(row_se['specificity']):.4f} | {float(row_raw['specificity']):.4f} | 0.9970 |
| ROC-AUC | {float(row_se['roc_auc']):.4f} | {float(row_raw['roc_auc']):.4f} | 1.0000 |
| PR-AUC | {float(row_se['pr_auc']):.4f} | {float(row_raw['pr_auc']):.4f} | — |
| Accuracy | {float(row_se['accuracy']):.4f} | {float(row_raw['accuracy']):.4f} | — |
| Inference (CPU) | {float(row_se['inference_ms_cpu']):.4f} ms/sample | {float(row_raw['inference_ms_cpu']):.4f} ms/sample | — |
| Inference (GPU) | {_fmt_gpu(row_se['inference_ms_gpu'])} | {_fmt_gpu(row_raw['inference_ms_gpu'])} | — |
| Model Size (total) | {float(row_se['model_size_mb']):.4f} MB | {float(row_raw['model_size_mb']):.4f} MB | — |

## Files
- `lstm.pt` — PyTorch `state_dict` for `FraudLSTM`
- `gru.pt` — PyTorch `state_dict` for `FraudGRU`
- `meta_mlp.joblib` — scikit-learn `MLPClassifier(hidden_layer_sizes=(16,))` meta-learner
- `scaler.joblib` — `StandardScaler` fit on train `Time` and `Amount`
- `models.py` — PyTorch model definitions (`FraudLSTM`, `FraudGRU`)
- `model_info.json` — metadata, training configuration, and test metrics

## Limitations
- **Gap vs. published numbers**: Paper B reports `1.000` sensitivity / `0.997` specificity / `1.000` ROC-AUC with SMOTE-ENN. On a strictly untouched imbalanced test split (resampling applied to training data only), our clean reproduction achieves `0.8243` sensitivity / `0.9979` specificity / `0.9398` ROC-AUC, suggesting possible resampling-before-splitting leakage in the original paper.
- **Tabular-as-sequence framing**: Treating PCA components `V1..V28` in arbitrary order as a 30-step time series imposes artificial sequential structure.
- **False-positive tradeoff**: SMOTE-ENN boosts recall (`0.8243` vs `0.7838` raw) at the cost of lower precision (`0.4013` vs `0.9063` raw) at threshold `0.5`.
- Trained on two days of European card transactions (September 2013); performance may drift on other populations.
"""


def main() -> None:
    t0 = time.perf_counter()
    api = HfApi()
    who = api.whoami()
    print(f"[push] Authenticated via HF CLI as: {who.get('name')}", flush=True)

    splits = prepare_or_load_splits(force_rebuild=False)
    scaler = joblib.load(SCALER_PATH)
    feature_names: list[str] = splits["feature_names"]
    scale_indices = [feature_names.index(c) for c in SCALE_COLS]

    metrics_df = pd.read_csv(METRICS_CSV).set_index("id")
    run_cfg = (
        json.loads(RUN_CONFIG_PATH.read_text(encoding="utf-8"))
        if RUN_CONFIG_PATH.exists()
        else {}
    )

    # 1) Select Paper A winner by validation F1
    best_a_id, best_a_label, best_a_path, best_a_val = select_best_paper_a(
        splits["X_val"], splits["y_val"]
    )
    row_a = metrics_df.loc[best_a_id]
    row_b_se = metrics_df.loc["PaperB_Ensemble_SMOTEENN"]
    row_b_raw = metrics_df.loc["PaperB_Ensemble_Raw"]

    # 2) Build test-only sample_transactions.json for the HF Space
    build_sample_transactions(
        splits["X_test"], splits["y_test"], feature_names, scaler, n_each=20
    )

    # 3) Stage & upload Paper A public model repo
    print(f"\n[push] Uploading Paper A -> https://huggingface.co/{REPO_A} ...", flush=True)
    with tempfile.TemporaryDirectory() as tmp_dir:
        stage_a = Path(tmp_dir) / "paper_a"
        stage_a.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_a_path, stage_a / "model.joblib")
        shutil.copy2(SCALER_PATH, stage_a / "scaler.joblib")
        info_a = {
            "model_id": best_a_id,
            "display_name": f"Paper A — {best_a_label}",
            "paper": "Jemai et al., IEEE Access 2024",
            "dataset": "mlg-ulb/creditcardfraud",
            "selection_criterion": "Highest F1 on validation split",
            "feature_names": feature_names,
            "scale_cols": SCALE_COLS,
            "scale_indices": scale_indices,
            "threshold": 0.5,
            "validation_metrics": best_a_val,
            "test_metrics": {
                k: (None if pd.isna(row_a[k]) else float(row_a[k]))
                for k in [
                    "precision",
                    "recall",
                    "f1",
                    "specificity",
                    "roc_auc",
                    "pr_auc",
                    "accuracy",
                    "inference_ms_cpu",
                    "inference_ms_gpu",
                    "model_size_mb",
                ]
            },
        }
        (stage_a / "model_info.json").write_text(
            json.dumps(info_a, indent=2), encoding="utf-8"
        )
        (stage_a / "README.md").write_text(
            _build_card_a(best_a_id, best_a_label, best_a_val, row_a),
            encoding="utf-8",
        )
        api.create_repo(
            repo_id=REPO_A, repo_type="model", private=False, exist_ok=True
        )
        api.upload_folder(
            folder_path=str(stage_a),
            repo_id=REPO_A,
            repo_type="model",
            commit_message=f"Upload best Paper A model ({best_a_id})",
        )
    print(f"[push] Uploaded: https://huggingface.co/{REPO_A}", flush=True)

    # 4) Stage & upload Paper B public model repo
    print(f"\n[push] Uploading Paper B -> https://huggingface.co/{REPO_B} ...", flush=True)
    with tempfile.TemporaryDirectory() as tmp_dir:
        stage_b = Path(tmp_dir) / "paper_b"
        stage_b.mkdir(parents=True, exist_ok=True)
        shutil.copy2(PAPER_B_DIR / "lstm_smoteenn.pt", stage_b / "lstm.pt")
        shutil.copy2(PAPER_B_DIR / "gru_smoteenn.pt", stage_b / "gru.pt")
        shutil.copy2(PAPER_B_DIR / "meta_smoteenn.joblib", stage_b / "meta_mlp.joblib")
        shutil.copy2(SCALER_PATH, stage_b / "scaler.joblib")
        shutil.copy2(MODELS_PY_PATH, stage_b / "models.py")
        info_b = {
            "model_id": "PaperB_Ensemble_SMOTEENN",
            "display_name": "Paper B — LSTM+GRU Stacking (SMOTE-ENN)",
            "paper": "Mienye & Sun, IEEE Access 2023",
            "dataset": "mlg-ulb/creditcardfraud",
            "feature_names": feature_names,
            "scale_cols": SCALE_COLS,
            "scale_indices": scale_indices,
            "threshold": 0.5,
            "run_config": run_cfg,
            "test_metrics": {
                k: (None if pd.isna(row_b_se[k]) else float(row_b_se[k]))
                for k in [
                    "precision",
                    "recall",
                    "f1",
                    "specificity",
                    "roc_auc",
                    "pr_auc",
                    "accuracy",
                    "inference_ms_cpu",
                    "inference_ms_gpu",
                    "model_size_mb",
                ]
            },
        }
        (stage_b / "model_info.json").write_text(
            json.dumps(info_b, indent=2), encoding="utf-8"
        )
        (stage_b / "README.md").write_text(
            _build_card_b(row_b_se, row_b_raw, run_cfg),
            encoding="utf-8",
        )
        api.create_repo(
            repo_id=REPO_B, repo_type="model", private=False, exist_ok=True
        )
        api.upload_folder(
            folder_path=str(stage_b),
            repo_id=REPO_B,
            repo_type="model",
            commit_message="Upload Paper B LSTM+GRU stacking ensemble (SMOTE-ENN, 10x10)",
        )
    print(f"[push] Uploaded: https://huggingface.co/{REPO_B}", flush=True)
    print(f"\n[push] Done in {time.perf_counter() - t0:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
