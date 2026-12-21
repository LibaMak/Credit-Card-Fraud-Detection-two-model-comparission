"""Paper A: Jemai et al., IEEE Access 2024 (European dataset only).

Models (exact paper hyperparameters):
- GaussianNB (defaults)
- RandomForestClassifier(n_estimators=5, max_samples=0.2, max_features=0.3, max_depth=3)
- XGBClassifier(n_estimators=5, max_depth=3)

Imbalance strategies (applied strictly to training data / CV training folds):
- RandomOverSampler (ros)
- RandomUnderSampler (rus)
- SMOTE (smote)

Reports 5-fold KFold CV scores on training data and saves all 9 final models.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import RANDOM_STATE, prepare_or_load_splits

MODELS_DIR = PROJECT_ROOT / "models" / "paper_a"
RESULTS_CV_PATH = PROJECT_ROOT / "results" / "paper_a_cv.json"


def make_model(model_key: str) -> Any:
    if model_key == "gnb":
        return GaussianNB()
    if model_key == "rf":
        return RandomForestClassifier(
            n_estimators=5,
            max_samples=0.2,
            max_features=0.3,
            max_depth=3,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    if model_key == "xgb":
        return XGBClassifier(
            n_estimators=5,
            max_depth=3,
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=-1,
        )
    raise ValueError(f"Unknown model_key: {model_key}")


def make_sampler(strategy_key: str) -> Any:
    if strategy_key == "ros":
        return RandomOverSampler(random_state=RANDOM_STATE)
    if strategy_key == "rus":
        return RandomUnderSampler(random_state=RANDOM_STATE)
    if strategy_key == "smote":
        return SMOTE(random_state=RANDOM_STATE)
    raise ValueError(f"Unknown strategy_key: {strategy_key}")


def compute_fold_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "specificity": specificity,
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
    }


def main() -> None:
    t0 = time.perf_counter()
    print("[paper_a] Starting Paper A pipeline (Jemai et al., 2024) ...", flush=True)

    splits = prepare_or_load_splits(force_rebuild=False)
    X_train = splits["X_train"]
    y_train = splits["y_train"]

    model_keys = ["gnb", "rf", "xgb"]
    model_labels = {"gnb": "GaussianNB", "rf": "RandomForest", "xgb": "XGBoost"}
    strategy_keys = ["ros", "rus", "smote"]
    strategy_labels = {"ros": "ROS", "rus": "RUS", "smote": "SMOTE"}
    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "specificity",
        "roc_auc",
        "pr_auc",
    ]

    # 1) 5-fold KFold CV strictly on training data
    kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    folds = list(kf.split(X_train, y_train))
    cv_results: dict[str, dict[str, Any]] = {}

    print("\n[paper_a] Running 5-fold KFold CV on training split ...", flush=True)
    for strat in strategy_keys:
        t_strat = time.perf_counter()
        per_model_folds: dict[str, list[dict[str, float]]] = {
            m: [] for m in model_keys
        }
        for fold_idx, (tr_idx, va_idx) in enumerate(folds, start=1):
            X_tr, y_tr = X_train[tr_idx], y_train[tr_idx]
            X_va, y_va = X_train[va_idx], y_train[va_idx]
            sampler = make_sampler(strat)
            X_res, y_res = sampler.fit_resample(X_tr, y_tr)
            for m_key in model_keys:
                model = make_model(m_key)
                model.fit(X_res, y_res)
                probs = model.predict_proba(X_va)[:, 1]
                per_model_folds[m_key].append(compute_fold_metrics(y_va, probs))
            print(
                f"  CV [{strategy_labels[strat]}] fold {fold_idx}/5 done "
                f"(resampled={len(y_res):,}, elapsed={time.perf_counter() - t_strat:.1f}s)",
                flush=True,
            )

        for m_key in model_keys:
            key = f"paper_a_{m_key}_{strat}"
            fold_list = per_model_folds[m_key]
            mean_m = {
                mn: float(np.mean([f[mn] for f in fold_list])) for mn in metric_names
            }
            std_m = {
                mn: float(np.std([f[mn] for f in fold_list])) for mn in metric_names
            }
            cv_results[key] = {
                "model": model_labels[m_key],
                "strategy": strategy_labels[strat],
                "folds": fold_list,
                "mean": mean_m,
                "std": std_m,
            }

    RESULTS_CV_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_CV_PATH.write_text(json.dumps(cv_results, indent=2), encoding="utf-8")
    print(f"\n[paper_a] Saved 5-fold CV summary -> {RESULTS_CV_PATH}", flush=True)

    print("\n[paper_a] 5-Fold CV Mean Scores (training split):")
    header = (
        f"{'Model':<14} {'Strategy':<7} {'Acc':>7} {'Prec':>7} {'Rec':>7} "
        f"{'F1':>7} {'Spec':>7} {'ROC-AUC':>8} {'PR-AUC':>8}"
    )
    print(header)
    print("-" * len(header))
    for entry in cv_results.values():
        m = entry["mean"]
        print(
            f"{entry['model']:<14} {entry['strategy']:<7} "
            f"{m['accuracy']:>7.4f} {m['precision']:>7.4f} {m['recall']:>7.4f} "
            f"{m['f1']:>7.4f} {m['specificity']:>7.4f} {m['roc_auc']:>8.4f} {m['pr_auc']:>8.4f}"
        )

    # 2) Train final 9 models on full resampled training split and save
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    print("\n[paper_a] Training & saving final 9 models on full train split ...", flush=True)
    for strat in strategy_keys:
        t_s = time.perf_counter()
        sampler = make_sampler(strat)
        X_res, y_res = sampler.fit_resample(X_train, y_train)
        print(
            f"  Strategy {strategy_labels[strat]}: resampled shape={X_res.shape}, "
            f"fraud={int(np.sum(y_res == 1)):,}, legit={int(np.sum(y_res == 0)):,}",
            flush=True,
        )
        for m_key in model_keys:
            model = make_model(m_key)
            t_m = time.perf_counter()
            model.fit(X_res, y_res)
            out_path = MODELS_DIR / f"paper_a_{m_key}_{strat}.joblib"
            joblib.dump(model, out_path)
            size_mb = out_path.stat().st_size / (1024**2)
            print(
                f"    Saved {out_path.name} ({size_mb:.4f} MB) in {time.perf_counter() - t_m:.2f}s",
                flush=True,
            )
        print(
            f"  Finished strategy {strategy_labels[strat]} in {time.perf_counter() - t_s:.2f}s",
            flush=True,
        )

    print(
        f"\n[paper_a] Complete! Total elapsed: {time.perf_counter() - t0:.2f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
