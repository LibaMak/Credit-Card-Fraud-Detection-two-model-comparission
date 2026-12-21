"""Unified evaluation of all 21 Paper A and Paper B models on the untouched test set.

Outputs:
- results/metrics.csv
- results/metrics.json (frontend-ready, includes downsampled ROC curves)
- results/roc_paper_a.png
- results/roc_paper_b.png
- results/roc_comparison_best.png
- results/cm_paper_a.png
- results/cm_paper_b.png
- results/comparison_with_papers.md
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import prepare_or_load_splits
from src.models import load_rnn_state, predict_proba_rnn

PAPER_A_DIR = PROJECT_ROOT / "models" / "paper_a"
PAPER_B_DIR = PROJECT_ROOT / "models" / "paper_b"
RESULTS_DIR = PROJECT_ROOT / "results"
REPORTED_PATH = PROJECT_ROOT / "paper_reported.json"
PAPER_A_CV_PATH = RESULTS_DIR / "paper_a_cv.json"
RUN_CONFIG_PATH = PAPER_B_DIR / "run_config.json"

THRESHOLD = 0.5
TIMING_ROWS = 1000
TIMING_REPEATS = 5
ROC_POINTS = 80


def _downsample_curve(
    x: np.ndarray, y: np.ndarray, n_points: int = ROC_POINTS
) -> tuple[list[float], list[float]]:
    if len(x) <= n_points:
        return [round(float(v), 5) for v in x], [round(float(v), 5) for v in y]
    idx = np.linspace(0, len(x) - 1, n_points, dtype=int)
    idx[0] = 0
    idx[-1] = len(x) - 1
    return [round(float(x[i]), 5) for i in idx], [round(float(y[i]), 5) for i in idx]


def _benchmark_ms_per_sample(
    fn: Callable[[], Any],
    n_rows: int,
    repeats: int = TIMING_REPEATS,
    sync_cuda: bool = False,
) -> float:
    # Warmup
    fn()
    if sync_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeats):
        fn()
        if sync_cuda:
            torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    return float((elapsed_s / repeats) * 1000.0 / n_rows)


def _time_xgb_gpu(model: Any, X_bench: np.ndarray) -> float | None:
    try:
        booster = model.get_booster()
        booster.set_param({"device": "cuda"})
        ms = _benchmark_ms_per_sample(
            lambda: model.predict_proba(X_bench), n_rows=len(X_bench)
        )
        booster.set_param({"device": "cpu"})
        return round(ms, 6)
    except Exception:
        try:
            model.get_booster().set_param({"device": "cpu"})
        except Exception:
            pass
        return None


def _compute_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = THRESHOLD
) -> dict[str, Any]:
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = (y_prob >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    pr_prec, pr_rec, _ = precision_recall_curve(y_true, y_prob)
    roc_fpr_ds, roc_tpr_ds = _downsample_curve(fpr, tpr, ROC_POINTS)
    return {
        "metrics": {
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "specificity": specificity,
            "roc_auc": float(roc_auc_score(y_true, y_prob)),
            "pr_auc": float(average_precision_score(y_true, y_prob)),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "roc_full": (fpr, tpr),
        "pr_full": (pr_rec, pr_prec),
        "roc_curve": {"fpr": roc_fpr_ds, "tpr": roc_tpr_ds},
        "cm": np.array([[tn, fp], [fn, tp]], dtype=np.int64),
    }


def _plot_cm(ax: plt.Axes, cm: np.ndarray, title: str) -> None:
    ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_title(title, fontsize=9, fontweight="bold")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Legit", "Fraud"], fontsize=8)
    ax.set_yticklabels(["Legit", "Fraud"], fontsize=8)
    ax.set_xlabel("Predicted", fontsize=8)
    ax.set_ylabel("Actual", fontsize=8)
    vmax = max(int(cm.max()), 1)
    for r in range(2):
        for c in range(2):
            val = int(cm[r, c])
            color = "white" if val > 0.55 * vmax else "#111827"
            ax.text(c, r, f"{val:,}", ha="center", va="center", color=color, fontsize=8)


def _save_plots(
    records: list[dict[str, Any]],
    extra: dict[str, dict[str, Any]],
) -> None:
    # 1) ROC curves — Paper A
    fig, ax = plt.subplots(figsize=(8, 6))
    for rec in records:
        if rec["paper"] == "A":
            fpr, tpr = extra[rec["id"]]["roc_full"]
            ax.plot(
                fpr,
                tpr,
                linewidth=1.6,
                label=f"{rec['model']} ({rec['strategy']}) AUC={rec['roc_auc']:.3f}",
            )
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5, label="Chance")
    ax.set_title("Paper A (Jemai et al., 2024) — Test ROC Curves", fontsize=12)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "roc_paper_a.png", dpi=150)
    plt.close(fig)

    # 2) ROC curves — Paper B (2 panels: Raw vs SMOTE-ENN)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
    for ax, strat, panel_title in zip(
        axes,
        ["Raw", "SMOTEENN"],
        ["Paper B — Without Resampling (Raw)", "Paper B — With SMOTE-ENN"],
    ):
        for rec in records:
            if rec["paper"] == "B" and rec["strategy"] == strat:
                fpr, tpr = extra[rec["id"]]["roc_full"]
                lw = 2.4 if rec["model"] == "Ensemble" else 1.5
                ax.plot(
                    fpr,
                    tpr,
                    linewidth=lw,
                    label=f"{rec['model']} AUC={rec['roc_auc']:.3f}",
                )
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
        ax.set_title(panel_title, fontsize=11)
        ax.set_xlabel("False Positive Rate")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "roc_paper_b.png", dpi=150)
    plt.close(fig)

    # 3) Best models comparison (ROC + PR curves)
    paper_a_recs = [r for r in records if r["paper"] == "A"]
    paper_b_raw = [r for r in records if r["paper"] == "B" and r["strategy"] == "Raw"]
    paper_b_se = [
        r for r in records if r["paper"] == "B" and r["strategy"] == "SMOTEENN"
    ]
    selected = []
    if paper_a_recs:
        selected.append(max(paper_a_recs, key=lambda r: r["roc_auc"]))
    for group in (paper_b_raw, paper_b_se):
        ens = [r for r in group if r["model"] == "Ensemble"]
        if ens:
            selected.append(ens[0])
        best_other = max(
            [r for r in group if r["model"] != "Ensemble"],
            key=lambda r: r["pr_auc"],
        )
        selected.append(best_other)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for rec in selected:
        fpr, tpr = extra[rec["id"]]["roc_full"]
        pr_rec, pr_prec = extra[rec["id"]]["pr_full"]
        lbl = f"P{rec['paper']} {rec['model']} ({rec['strategy']})"
        axes[0].plot(fpr, tpr, linewidth=1.9, label=f"{lbl} AUC={rec['roc_auc']:.3f}")
        axes[1].plot(
            pr_rec, pr_prec, linewidth=1.9, label=f"{lbl} AP={rec['pr_auc']:.3f}"
        )
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    axes[0].set_title("Top Models — ROC Curve Comparison", fontsize=11)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="lower right")

    axes[1].set_title("Top Models — Precision-Recall Comparison", fontsize=11)
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "roc_comparison_best.png", dpi=150)
    plt.close(fig)

    # 4) Confusion matrices — Paper A (3x3)
    models_a = ["GaussianNB", "RandomForest", "XGBoost"]
    strats_a = ["ROS", "RUS", "SMOTE"]
    fig, axes = plt.subplots(3, 3, figsize=(10.5, 9.5))
    for r_idx, m_name in enumerate(models_a):
        for c_idx, s_name in enumerate(strats_a):
            rec = next(
                x
                for x in records
                if x["paper"] == "A"
                and x["model"] == m_name
                and x["strategy"] == s_name
            )
            _plot_cm(
                axes[r_idx, c_idx],
                extra[rec["id"]]["cm"],
                f"{m_name} ({s_name})\nF1={rec['f1']:.3f} | Rec={rec['recall']:.3f}",
            )
    fig.suptitle("Paper A — Test Confusion Matrices (threshold=0.5)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(RESULTS_DIR / "cm_paper_a.png", dpi=150)
    plt.close(fig)

    # 5) Confusion matrices — Paper B (2x6)
    models_b = ["AdaBoost", "RandomForest", "MLP", "LSTM", "GRU", "Ensemble"]
    strats_b = ["Raw", "SMOTEENN"]
    fig, axes = plt.subplots(2, 6, figsize=(18, 6.4))
    for r_idx, s_name in enumerate(strats_b):
        for c_idx, m_name in enumerate(models_b):
            rec = next(
                x
                for x in records
                if x["paper"] == "B"
                and x["model"] == m_name
                and x["strategy"] == s_name
            )
            _plot_cm(
                axes[r_idx, c_idx],
                extra[rec["id"]]["cm"],
                f"{m_name} ({s_name})\nF1={rec['f1']:.3f} | Rec={rec['recall']:.3f}",
            )
    fig.suptitle("Paper B — Test Confusion Matrices (threshold=0.5)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(RESULTS_DIR / "cm_paper_b.png", dpi=150)
    plt.close(fig)


def _write_comparison_md(
    records: list[dict[str, Any]],
    reported: dict[str, Any],
    paper_a_cv: dict[str, Any],
    run_cfg: dict[str, Any],
    test_size: int,
    test_fraud: int,
) -> None:
    lines: list[str] = []
    lines.append("# Comparison with Published IEEE Access Results")
    lines.append("")
    lines.append(
        f"Evaluated on the same untouched stratified 15% test set "
        f"(`{test_size:,}` rows, `{test_fraud}` fraud = "
        f"`{test_fraud / test_size * 100:.4f}%`) at threshold `0.5`."
    )
    lines.append(
        f"Paper B training configuration: `fast_mode={run_cfg.get('fast_mode')}`, "
        f"`n_folds={run_cfg.get('n_folds')}`, `epochs={run_cfg.get('epochs')}`, "
        f"`torch={run_cfg.get('torch_version')}`, `device={run_cfg.get('device')}`."
    )
    lines.append("")

    # Paper A comparison
    lines.append("## 1. Paper A — Jemai et al. (*IEEE Access*, 2024)")
    lines.append(
        "Paper A provides no numeric summary table; qualitatively it reports **XGBoost best**, "
        "**Naive Bayes worst** (best NB accuracy `0.86` with SMOTE), **SMOTE best strategy**, "
        "and **random undersampling worst strategy**."
    )
    lines.append("")
    lines.append(
        "| Model | Strategy | Test Acc | Test Prec | Test Rec | Test F1 | Test Spec | ROC-AUC | PR-AUC | CV Mean F1 | CV Mean ROC-AUC |"
    )
    lines.append(
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    short_map = {"GaussianNB": "gnb", "RandomForest": "rf", "XGBoost": "xgb"}
    for rec in [r for r in records if r["paper"] == "A"]:
        cv_key = f"paper_a_{short_map[rec['model']]}_{rec['strategy'].lower()}"
        cv_entry = paper_a_cv.get(cv_key, {}).get("mean", {})
        cv_f1 = f"{cv_entry.get('f1', float('nan')):.4f}" if cv_entry else "—"
        cv_auc = f"{cv_entry.get('roc_auc', float('nan')):.4f}" if cv_entry else "—"
        lines.append(
            f"| {rec['model']} | {rec['strategy']} | {rec['accuracy']:.4f} | "
            f"{rec['precision']:.4f} | {rec['recall']:.4f} | {rec['f1']:.4f} | "
            f"{rec['specificity']:.4f} | {rec['roc_auc']:.4f} | {rec['pr_auc']:.4f} | "
            f"{cv_f1} | {cv_auc} |"
        )
    lines.append("")

    pa_nb_smote = next(
        (
            r
            for r in records
            if r["paper"] == "A"
            and r["model"] == "GaussianNB"
            and r["strategy"] == "SMOTE"
        ),
        None,
    )
    if pa_nb_smote:
        lines.append(
            f"- **GaussianNB + SMOTE accuracy**: measured `{pa_nb_smote['accuracy']:.4f}` "
            f"vs. reported `0.8600` (delta `{pa_nb_smote['accuracy'] - 0.86:+.4f}`)."
        )
    by_strat: dict[str, list[float]] = {}
    for r in records:
        if r["paper"] == "A":
            by_strat.setdefault(r["strategy"], []).append(r["f1"])
    strat_avg = ", ".join(
        f"{k}: {np.mean(v):.4f}" for k, v in sorted(by_strat.items())
    )
    lines.append(f"- **Mean Test F1 by Paper A strategy**: {strat_avg}.")
    lines.append("")

    # Paper B comparison
    lines.append("## 2. Paper B — Mienye & Sun (*IEEE Access*, 2023)")
    for strat_label, rep_key, section_title in [
        ("Raw", "without_resampling", "2.1 Without Resampling (Raw)"),
        ("SMOTEENN", "with_smoteenn", "2.2 With SMOTE-ENN"),
    ]:
        lines.append(f"### {section_title}")
        lines.append(
            "| Model | Our Sens | Paper Sens | Δ Sens | Our Spec | Paper Spec | Δ Spec | Our AUC | Paper AUC | Δ AUC | Test F1 | PR-AUC |"
        )
        lines.append(
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        )
        rep_table = reported["paper_b"][rep_key]
        for model_name in [
            "Ensemble",
            "AdaBoost",
            "RandomForest",
            "MLP",
            "LSTM",
            "GRU",
        ]:
            rec = next(
                r
                for r in records
                if r["paper"] == "B"
                and r["strategy"] == strat_label
                and r["model"] == model_name
            )
            rep = rep_table[model_name]
            ds = rec["recall"] - rep["sensitivity"]
            dsp = rec["specificity"] - rep["specificity"]
            da = rec["roc_auc"] - rep["roc_auc"]
            lines.append(
                f"| {model_name} | {rec['recall']:.4f} | {rep['sensitivity']:.3f} | "
                f"{ds:+.4f} | {rec['specificity']:.4f} | {rep['specificity']:.3f} | "
                f"{dsp:+.4f} | {rec['roc_auc']:.4f} | {rep['roc_auc']:.3f} | "
                f"{da:+.4f} | {rec['f1']:.4f} | {rec['pr_auc']:.4f} |"
            )
        lines.append("")

    # Analytical explanation
    lines.append("## 3. Why Our Numbers Differ from the Published Papers")
    lines.append("")
    lines.append(
        "### 3.1 Split Protocol & Possible Resampling Leakage in Paper B\n"
        "- In this reproduction, we apply a strict **stratified 70/15/15 split** (`random_state=42`) "
        "and fit `StandardScaler` on training data only. **All** resampling (ROS, RUS, SMOTE, SMOTE-ENN) "
        "occurs strictly inside the training split (or strictly inside each CV training fold).\n"
        "- Paper B reports **1.000 sensitivity, 0.997 specificity, and 1.000 ROC-AUC** for its SMOTE-ENN "
        "Ensemble. On the real-world imbalanced test set (`~0.173%` fraud), achieving zero false negatives "
        "and near-zero false positives simultaneously is strongly consistent with **resampling before "
        "splitting** (data leakage), where synthetic SMOTE neighbors generated from the full dataset end up "
        "in both train and test sets, making test evaluation artificially easy.\n"
        "- When evaluated cleanly on an untouched test split, SMOTE-ENN typically boosts recall/sensitivity "
        "substantially relative to raw training, often at the cost of lower precision (more false positives)."
    )
    lines.append("")
    lines.append(
        "### 3.2 Hyperparameters & Training Budget\n"
        "- **Paper A** uses deliberately very shallow ensembles (`n_estimators=5, max_depth=3`, RF with "
        "`max_samples=0.2, max_features=0.3`). With only 5 trees of depth 3, decision boundaries are coarse "
        "and sensitive to which majority samples appear under random undersampling.\n"
        "- **Paper B** in our Phase 1 verification run uses "
        f"`FAST={run_cfg.get('fast_mode')}` (`{run_cfg.get('n_folds')}` folds, `{run_cfg.get('epochs')}` epochs) "
        "with a PyTorch `hidden=64` single-layer LSTM/GRU treating the 30 tabular features as a `(30, 1)` "
        "sequence. Arbitrary ordering of PCA components `V1..V28` is not a true temporal sequence, so with "
        "few epochs on raw heavily-imbalanced data (0.173% positives), sigmoid BCE classifiers can under-predict "
        "the minority class at threshold `0.5` unless tuned or trained longer (`--full`: 10 folds × 10 epochs)."
    )
    lines.append("")
    lines.append(
        "### 3.3 Why Accuracy Is Misleading Under Severe Class Imbalance\n"
        "- In `creditcard.csv`, **99.827%** of transactions are legitimate. A trivial model that always "
        "predicts `0` (legitimate) achieves **99.83% accuracy** while catching **0% of fraud**.\n"
        "- High specificity (`tn / (tn + fp)`) is similarly easy to achieve when `tn` is ~42,648 rows.\n"
        "- For fraud detection, **PR-AUC**, **Recall (Sensitivity)**, **Precision**, and **F1** are far more "
        "informative than Accuracy or even ROC-AUC (a 1% false-positive rate still generates ~426 false alarms "
        "on 42,648 legitimate transactions, outnumbering the 74 actual frauds nearly 6-to-1)."
    )
    lines.append("")
    cuda_ok = bool(run_cfg.get("cuda_available"))
    dev_name = run_cfg.get("device_name", "CPU")
    torch_ver = run_cfg.get("torch_version", "unknown")
    if cuda_ok:
        hw_line = (
            f"- This machine has an **{dev_name}** (6 GB VRAM). PyTorch `{torch_ver}` "
            f"runs with CUDA enabled (`cuda_available=True`), so LSTM/GRU training and GPU "
            f"inference run on CUDA (with CPU latency also benchmarked on 1,000 test rows). "
            f"XGBoost GPU timing is measured directly on CUDA; pure scikit-learn estimators "
            f"remain CPU-only (`inference_ms_gpu=null`)."
        )
    else:
        hw_line = (
            f"- This machine has an NVIDIA RTX 4050 (6 GB VRAM), but the active PyTorch "
            f"wheel is `{torch_ver}` (CPU build, `cuda_available=False`), so PyTorch "
            f"LSTM/GRU training and inference fall back to CPU. XGBoost GPU timing is "
            f"measured directly on CUDA when available."
        )
    lines.append(
        "### 3.4 Hardware & Framework Differences\n"
        f"{hw_line}\n"
        "- Framework differences (PyTorch vs TensorFlow/Keras, scikit-learn `1.7.2`, XGBoost `3.2.0`, "
        "imbalanced-learn `0.14.2`) introduce minor numerical and default-parameter differences relative "
        "to older published experiments."
    )
    lines.append("")

    out_path = RESULTS_DIR / "comparison_with_papers.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.perf_counter()
    print("[evaluate] Starting unified evaluation on untouched test set ...", flush=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    splits = prepare_or_load_splits(force_rebuild=False)
    X_test = splits["X_test"]
    y_test = splits["y_test"]
    X_bench = X_test[:TIMING_ROWS]

    reported = json.loads(REPORTED_PATH.read_text(encoding="utf-8"))
    paper_a_cv = (
        json.loads(PAPER_A_CV_PATH.read_text(encoding="utf-8"))
        if PAPER_A_CV_PATH.exists()
        else {}
    )
    run_cfg = (
        json.loads(RUN_CONFIG_PATH.read_text(encoding="utf-8"))
        if RUN_CONFIG_PATH.exists()
        else {}
    )

    torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records: list[dict[str, Any]] = []
    extra: dict[str, dict[str, Any]] = {}

    # 1) Paper A — 9 models
    print("\n[evaluate] Evaluating Paper A (9 models) ...", flush=True)
    pa_models = [("gnb", "GaussianNB"), ("rf", "RandomForest"), ("xgb", "XGBoost")]
    pa_strats = [("ros", "ROS"), ("rus", "RUS"), ("smote", "SMOTE")]
    for m_key, m_name in pa_models:
        for s_key, s_name in pa_strats:
            path = PAPER_A_DIR / f"paper_a_{m_key}_{s_key}.joblib"
            model = joblib.load(path)
            y_prob = model.predict_proba(X_test)[:, 1]
            res = _compute_metrics(y_test, y_prob)

            cpu_ms = round(
                _benchmark_ms_per_sample(
                    lambda m=model: m.predict_proba(X_bench), n_rows=len(X_bench)
                ),
                6,
            )
            gpu_ms = _time_xgb_gpu(model, X_bench) if m_key == "xgb" else None
            size_mb = round(path.stat().st_size / (1024**2), 6)

            rec_id = f"PaperA_{m_name}_{s_name}"
            rec = {
                "id": rec_id,
                "paper": "A",
                "model": m_name,
                "strategy": s_name,
                "threshold": THRESHOLD,
                **res["metrics"],
                "inference_ms_cpu": cpu_ms,
                "inference_ms_gpu": gpu_ms,
                "model_size_mb": size_mb,
                "roc_curve": res["roc_curve"],
            }
            records.append(rec)
            extra[rec_id] = res
            print(
                f"  {rec_id:<30} Rec={rec['recall']:.4f} Prec={rec['precision']:.4f} "
                f"F1={rec['f1']:.4f} AUC={rec['roc_auc']:.4f} PR={rec['pr_auc']:.4f} "
                f"CPU={cpu_ms:.4f}ms GPU={gpu_ms}",
                flush=True,
            )

    # 2) Paper B — 12 models (6 Raw + 6 SMOTE-ENN)
    print("\n[evaluate] Evaluating Paper B (12 models: 6 Raw + 6 SMOTE-ENN) ...", flush=True)
    for regime, strat_label in [("raw", "Raw"), ("smoteenn", "SMOTEENN")]:
        # Sklearn baselines
        for m_key, m_name in [
            ("adaboost", "AdaBoost"),
            ("rf", "RandomForest"),
            ("mlp", "MLP"),
        ]:
            path = PAPER_B_DIR / f"{m_key}_{regime}.joblib"
            model = joblib.load(path)
            y_prob = model.predict_proba(X_test)[:, 1]
            res = _compute_metrics(y_test, y_prob)
            cpu_ms = round(
                _benchmark_ms_per_sample(
                    lambda m=model: m.predict_proba(X_bench), n_rows=len(X_bench)
                ),
                6,
            )
            size_mb = round(path.stat().st_size / (1024**2), 6)
            rec_id = f"PaperB_{m_name}_{strat_label}"
            rec = {
                "id": rec_id,
                "paper": "B",
                "model": m_name,
                "strategy": strat_label,
                "threshold": THRESHOLD,
                **res["metrics"],
                "inference_ms_cpu": cpu_ms,
                "inference_ms_gpu": None,
                "model_size_mb": size_mb,
                "roc_curve": res["roc_curve"],
            }
            records.append(rec)
            extra[rec_id] = res
            print(
                f"  {rec_id:<30} Rec={rec['recall']:.4f} Prec={rec['precision']:.4f} "
                f"F1={rec['f1']:.4f} AUC={rec['roc_auc']:.4f} PR={rec['pr_auc']:.4f} "
                f"CPU={cpu_ms:.4f}ms",
                flush=True,
            )

        # PyTorch LSTM & GRU on CPU
        cpu_dev = torch.device("cpu")
        lstm_path = PAPER_B_DIR / f"lstm_{regime}.pt"
        gru_path = PAPER_B_DIR / f"gru_{regime}.pt"
        meta_path = PAPER_B_DIR / f"meta_{regime}.joblib"

        lstm_cpu = load_rnn_state("lstm", lstm_path, device=cpu_dev)
        gru_cpu = load_rnn_state("gru", gru_path, device=cpu_dev)
        meta = joblib.load(meta_path)

        p_lstm = predict_proba_rnn(lstm_cpu, X_test, batch_size=512, device=cpu_dev)
        p_gru = predict_proba_rnn(gru_cpu, X_test, batch_size=512, device=cpu_dev)
        stack_X = np.column_stack([p_lstm, p_gru]).astype(np.float32)
        p_ens = meta.predict_proba(stack_X)[:, 1]

        # Optional GPU timing if torch CUDA is available
        lstm_gpu = gru_gpu = None
        if torch_device.type == "cuda":
            lstm_gpu = load_rnn_state("lstm", lstm_path, device=torch_device)
            gru_gpu = load_rnn_state("gru", gru_path, device=torch_device)

        for m_name, probs, path_list, cpu_fn, gpu_fn in [
            (
                "LSTM",
                p_lstm,
                [lstm_path],
                lambda lm=lstm_cpu: predict_proba_rnn(
                    lm, X_bench, batch_size=512, device=cpu_dev
                ),
                (
                    lambda lm=lstm_gpu: predict_proba_rnn(
                        lm, X_bench, batch_size=512, device=torch_device
                    )
                )
                if lstm_gpu is not None
                else None,
            ),
            (
                "GRU",
                p_gru,
                [gru_path],
                lambda gm=gru_cpu: predict_proba_rnn(
                    gm, X_bench, batch_size=512, device=cpu_dev
                ),
                (
                    lambda gm=gru_gpu: predict_proba_rnn(
                        gm, X_bench, batch_size=512, device=torch_device
                    )
                )
                if gru_gpu is not None
                else None,
            ),
            (
                "Ensemble",
                p_ens,
                [lstm_path, gru_path, meta_path],
                lambda lm=lstm_cpu, gm=gru_cpu, mm=meta: mm.predict_proba(
                    np.column_stack(
                        [
                            predict_proba_rnn(
                                lm, X_bench, batch_size=512, device=cpu_dev
                            ),
                            predict_proba_rnn(
                                gm, X_bench, batch_size=512, device=cpu_dev
                            ),
                        ]
                    )
                )[:, 1],
                (
                    lambda lm=lstm_gpu, gm=gru_gpu, mm=meta: mm.predict_proba(
                        np.column_stack(
                            [
                                predict_proba_rnn(
                                    lm, X_bench, batch_size=512, device=torch_device
                                ),
                                predict_proba_rnn(
                                    gm, X_bench, batch_size=512, device=torch_device
                                ),
                            ]
                        )
                    )[:, 1]
                )
                if (lstm_gpu is not None and gru_gpu is not None)
                else None,
            ),
        ]:
            res = _compute_metrics(y_test, probs)
            cpu_ms = round(
                _benchmark_ms_per_sample(cpu_fn, n_rows=len(X_bench)), 6
            )
            gpu_ms = (
                round(
                    _benchmark_ms_per_sample(
                        gpu_fn, n_rows=len(X_bench), sync_cuda=True
                    ),
                    6,
                )
                if gpu_fn is not None
                else None
            )
            size_mb = round(
                sum(p.stat().st_size for p in path_list) / (1024**2), 6
            )
            rec_id = f"PaperB_{m_name}_{strat_label}"
            rec = {
                "id": rec_id,
                "paper": "B",
                "model": m_name,
                "strategy": strat_label,
                "threshold": THRESHOLD,
                **res["metrics"],
                "inference_ms_cpu": cpu_ms,
                "inference_ms_gpu": gpu_ms,
                "model_size_mb": size_mb,
                "roc_curve": res["roc_curve"],
            }
            records.append(rec)
            extra[rec_id] = res
            print(
                f"  {rec_id:<30} Rec={rec['recall']:.4f} Prec={rec['precision']:.4f} "
                f"F1={rec['f1']:.4f} AUC={rec['roc_auc']:.4f} PR={rec['pr_auc']:.4f} "
                f"CPU={cpu_ms:.4f}ms GPU={gpu_ms}",
                flush=True,
            )

    # Save CSV (without nested roc_curve)
    csv_rows = [{k: v for k, v in r.items() if k != "roc_curve"} for r in records]
    df_out = pd.DataFrame(csv_rows)
    csv_path = RESULTS_DIR / "metrics.csv"
    df_out.to_csv(csv_path, index=False)
    print(f"\n[evaluate] Saved {csv_path} ({len(df_out)} models).", flush=True)

    # Save JSON (frontend-ready)
    json_payload = {
        "metadata": {
            "dataset": "data/creditcard.csv",
            "test_rows": int(len(y_test)),
            "test_fraud": int(np.sum(y_test == 1)),
            "test_legit": int(np.sum(y_test == 0)),
            "threshold": THRESHOLD,
            "timing_rows": TIMING_ROWS,
            "timing_repeats": TIMING_REPEATS,
            "paper_b_run_config": run_cfg,
            "torch_cuda_available": bool(torch.cuda.is_available()),
        },
        "models": records,
        "paper_a_cv": paper_a_cv,
        "paper_reported": reported,
    }
    json_path = RESULTS_DIR / "metrics.json"
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    print(f"[evaluate] Saved {json_path}.", flush=True)

    # Generate plots
    _save_plots(records, extra)
    print("[evaluate] Saved 5 PNG plots in results/.", flush=True)

    # Generate comparison markdown
    _write_comparison_md(
        records=records,
        reported=reported,
        paper_a_cv=paper_a_cv,
        run_cfg=run_cfg,
        test_size=len(y_test),
        test_fraud=int(np.sum(y_test == 1)),
    )
    print(f"[evaluate] Saved {RESULTS_DIR / 'comparison_with_papers.md'}.", flush=True)
    print(f"[evaluate] Complete! Elapsed: {time.perf_counter() - t0:.2f}s.", flush=True)


if __name__ == "__main__":
    main()
