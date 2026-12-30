"""PART 1: Leakage-free model improvement, ablation, calibration, and single test evaluation.

- Reuses cached stratified 70/15/15 split (data/splits.npz) and models/scaler.joblib.
- Keeps existing Paper A & Paper B baseline models and results/* completely untouched.
- Uses ONLY train+val (X_dev, 242,085 rows, 418 frauds) with RepeatedStratifiedKFold(5x3).
- Evaluates winners EXACTLY ONCE on the untouched test split (42,722 rows, 74 frauds).
- Does NOT export JS weights, update results/metrics.json, or push to Hugging Face Hub.
"""

from __future__ import annotations

import copy
import json
import math
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "12")
import random
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import EditedNearestNeighbours
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb

    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

# Ensure src/ imports work when invoked as `python src/improve.py`
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data import SCALER_PATH, prepare_or_load_splits  # noqa: E402
from models import FraudGRU, FraudLSTM, get_device, load_rnn_state, predict_proba_rnn, set_seed  # noqa: E402

RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 3
FP_COST_EUR = 5.0
MIN_PREC_RULE = 0.90
MAX_EXPORT_MB = 5.0
BOOTSTRAP_N = 1000

OUT_MODEL_DIR = PROJECT_ROOT / "models" / "improved"
OUT_METRICS_CSV = PROJECT_ROOT / "results" / "improved_metrics.csv"
OUT_CI_CSV = PROJECT_ROOT / "results" / "improved_ci.csv"
OUT_REPORT_MD = PROJECT_ROOT / "results" / "improvement_report.md"


# ---------------------------------------------------------------------------
# Cost, Threshold & Export-Size Helpers
# ---------------------------------------------------------------------------
def total_cost_eur(y_true: np.ndarray, y_pred: np.ndarray, amount_raw: np.ndarray) -> float:
    fn_mask = (y_true == 1) & (y_pred == 0)
    fp_mask = (y_true == 0) & (y_pred == 1)
    return float(np.sum(amount_raw[fn_mask]) + FP_COST_EUR * int(np.sum(fp_mask)))


def recover_raw_time_amount(X_scaled: np.ndarray, scaler: StandardScaler) -> tuple[np.ndarray, np.ndarray]:
    raw = scaler.inverse_transform(X_scaled[:, [0, 29]].astype(np.float64))
    time_raw = np.maximum(raw[:, 0], 0.0).astype(np.float32)
    amount_raw = np.maximum(raw[:, 1], 0.0).astype(np.float32)
    return time_raw, amount_raw


def make_extra_features(time_raw: np.ndarray, amount_raw: np.ndarray) -> np.ndarray:
    log_amt = np.log1p(np.maximum(amount_raw, 0.0)).astype(np.float32)
    hour = ((np.maximum(time_raw, 0.0) // 3600.0) % 24.0).astype(np.float32)
    return np.column_stack([log_amt, hour]).astype(np.float32)


def append_scaled_extra(
    X_fit: np.ndarray,
    extra_fit: np.ndarray,
    *others: tuple[np.ndarray, np.ndarray],
) -> tuple[list[np.ndarray], StandardScaler]:
    ext_scaler = StandardScaler()
    ex_fit_s = ext_scaler.fit_transform(extra_fit).astype(np.float32)
    out = [np.hstack([X_fit, ex_fit_s]).astype(np.float32)]
    for X_o, ex_o in others:
        ex_o_s = ext_scaler.transform(ex_o).astype(np.float32)
        out.append(np.hstack([X_o, ex_o_s]).astype(np.float32))
    return out, ext_scaler


def evaluate_probs_at_threshold(
    y_true: np.ndarray, probs: np.ndarray, amount_raw: np.ndarray, threshold: float
) -> dict[str, Any]:
    y_pred = (probs >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    cost = total_cost_eur(y_true, y_pred, amount_raw)
    return {
        "threshold": float(threshold),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "specificity": spec,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "total_cost_eur": cost,
    }


def compute_oof_summary(
    y_true: np.ndarray, probs: np.ndarray, amount_raw: np.ndarray
) -> dict[str, Any]:
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    roc_auc = float(roc_auc_score(y_true, probs))
    pr_auc = float(average_precision_score(y_true, probs))
    brier = float(brier_score_loss(y_true, probs))

    prec_arr, rec_arr, thr_arr = precision_recall_curve(y_true, probs)
    # precision_recall_curve returns len(thr)+1 for prec/rec
    p_valid = prec_arr[:-1]
    r_valid = rec_arr[:-1]
    f1_arr = np.where((p_valid + r_valid) > 0, 2 * p_valid * r_valid / (p_valid + r_valid), 0.0)
    best_f1_idx = int(np.argmax(f1_arr))
    thr_max_f1 = float(thr_arr[best_f1_idx])
    f1_best = float(f1_arr[best_f1_idx])

    p90_mask = p_valid >= 0.90
    rec_at_p90 = float(np.max(r_valid[p90_mask])) if np.any(p90_mask) else 0.0
    p95_mask = p_valid >= 0.95
    rec_at_p95 = float(np.max(r_valid[p95_mask])) if np.any(p95_mask) else 0.0

    # Candidate threshold grid combining PR curve quantiles + fine linear grid
    grid_parts = [np.linspace(0.005, 0.995, 397)]
    if len(thr_arr) <= 2000:
        grid_parts.append(thr_arr)
    else:
        idx = np.linspace(0, len(thr_arr) - 1, 1500, dtype=int)
        grid_parts.append(thr_arr[idx])
    # Also explicitly include thresholds where precision >= 0.90
    if np.any(p90_mask):
        p90_thrs = thr_arr[p90_mask]
        if len(p90_thrs) > 400:
            p90_thrs = p90_thrs[np.linspace(0, len(p90_thrs) - 1, 400, dtype=int)]
        grid_parts.append(p90_thrs)
    cand_thrs = np.unique(np.clip(np.concatenate(grid_parts), 1e-4, 1.0 - 1e-4))

    # Fast exact vectorized cost evaluation across sorted probs
    order = np.argsort(-probs)
    p_sorted = probs[order]
    y_sorted = y_true[order]
    a_sorted = amount_raw[order]
    total_fraud_amt = float(np.sum(a_sorted[y_sorted == 1]))
    total_pos = int(np.sum(y_sorted == 1))

    cum_tp = np.cumsum(y_sorted == 1)
    cum_fp = np.cumsum(y_sorted == 0)
    cum_tp_amt = np.cumsum(np.where(y_sorted == 1, a_sorted, 0.0))

    # Number of predicted positives where p >= t
    k = np.searchsorted(-p_sorted, -cand_thrs, side="right")
    tp = np.where(k > 0, cum_tp[np.maximum(k - 1, 0)], 0)
    fp = np.where(k > 0, cum_fp[np.maximum(k - 1, 0)], 0)
    tp_amt = np.where(k > 0, cum_tp_amt[np.maximum(k - 1, 0)], 0.0)
    fn_amt = total_fraud_amt - tp_amt
    costs = fn_amt + FP_COST_EUR * fp
    precs = np.where((tp + fp) > 0, tp / np.maximum(tp + fp, 1), 0.0)
    recs = tp / max(total_pos, 1)
    f1s = np.where((precs + recs) > 0, 2 * precs * recs / np.maximum(precs + recs, 1e-12), 0.0)

    # Unconstrained minimum total cost
    uc_idx = int(np.argmin(costs))
    thr_min_cost_uc = float(cand_thrs[uc_idx])
    cost_min_uc = float(costs[uc_idx])
    prec_uc = float(precs[uc_idx])
    rec_uc = float(recs[uc_idx])
    f1_uc = float(f1s[uc_idx])

    # Constrained minimum total cost with OOF precision >= 0.90 (selection rule)
    elig_mask = precs >= MIN_PREC_RULE
    if np.any(elig_mask):
        elig_indices = np.where(elig_mask)[0]
        best_elig_idx = int(elig_indices[np.argmin(costs[elig_indices])])
        eligible_p90 = True
        thr_sel = float(cand_thrs[best_elig_idx])
        cost_sel = float(costs[best_elig_idx])
        prec_sel = float(precs[best_elig_idx])
        rec_sel = float(recs[best_elig_idx])
        f1_sel = float(f1s[best_elig_idx])
    else:
        eligible_p90 = False
        thr_sel = thr_min_cost_uc
        cost_sel = cost_min_uc
        prec_sel = prec_uc
        rec_sel = rec_uc
        f1_sel = f1_uc

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier": brier,
        "f1_best": f1_best,
        "thr_max_f1": thr_max_f1,
        "recall_at_p90": rec_at_p90,
        "recall_at_p95": rec_at_p95,
        "eligible_p90": eligible_p90,
        "thr_min_cost_p90": thr_sel,
        "total_cost_p90": cost_sel,
        "prec_at_p90_cost": prec_sel,
        "rec_at_p90_cost": rec_sel,
        "f1_at_p90_cost": f1_sel,
        "thr_min_cost_unconstrained": thr_min_cost_uc,
        "total_cost_unconstrained": cost_min_uc,
        "prec_at_uc_cost": prec_uc,
        "rec_at_uc_cost": rec_uc,
        "f1_at_uc_cost": f1_uc,
    }


def estimate_export_mb(model_obj: Any, kind: str) -> float:
    """Rough compact JSON export size (MB) matching src/export_weights.py format."""
    if kind == "xgb":
        dump = model_obj.get_booster().get_dump(dump_format="json")
        # Compact node arrays are ~0.32x raw JSON dump text
        raw_bytes = sum(len(t) for t in dump)
        return float((raw_bytes * 0.35) / (1024 * 1024))
    if kind == "lgbm":
        info = model_obj.booster_.dump_model()
        raw_bytes = len(json.dumps(info, separators=(",", ":")))
        return float((raw_bytes * 0.40) / (1024 * 1024))
    if kind == "rf":
        total_nodes = sum(est.tree_.node_count for est in model_obj.estimators_)
        # ~32 bytes/node in compact JSON arrays
        return float((total_nodes * 32) / (1024 * 1024))
    if kind == "mlp":
        n_params = sum(c.size for c in model_obj.coefs_) + sum(b.size for b in model_obj.intercepts_)
        # Base64 float32 ~5.33 bytes/param
        return float((n_params * 5.4) / (1024 * 1024))
    if kind == "lstm_gru":
        lstm_m, gru_m, meta_m = model_obj
        if hasattr(meta_m, "coefs_"):
            meta_params = sum(c.size for c in meta_m.coefs_) + sum(b.size for b in meta_m.intercepts_)
        else:
            meta_params = int(meta_m.coef_.size + meta_m.intercept_.size)
        n_params = (
            sum(p.numel() for p in lstm_m.parameters())
            + sum(p.numel() for p in gru_m.parameters())
            + meta_params
        )
        return float((n_params * 5.4) / (1024 * 1024))
    return 0.0


# ---------------------------------------------------------------------------
# PyTorch Tuned LSTM+GRU Weighted Training with Early Stopping
# ---------------------------------------------------------------------------
def train_rnn_es(
    model_type: str,
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_es: np.ndarray,
    y_es: np.ndarray,
    device: torch.device,
    pos_weight: float = 15.0,
    max_epochs: int = 18,
    patience: int = 4,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    grad_clip: float = 1.0,
    seed: int = 42,
) -> tuple[nn.Module, int, float]:
    set_seed(seed)
    model: nn.Module = (
        FraudLSTM(input_size=1, hidden_size=64, num_layers=1)
        if model_type == "lstm"
        else FraudGRU(input_size=1, hidden_size=64, num_layers=1)
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    pw = torch.tensor([pos_weight], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)

    Xt = torch.from_numpy(np.ascontiguousarray(X_fit, dtype=np.float32)).unsqueeze(-1).to(device)
    yt = torch.from_numpy(np.ascontiguousarray(y_fit, dtype=np.float32)).to(device)
    Xe = torch.from_numpy(np.ascontiguousarray(X_es, dtype=np.float32)).unsqueeze(-1).to(device)

    n = Xt.shape[0]
    best_pr = -1.0
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    no_imp = 0

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            xb = Xt[idx]
            yb = yt[idx]
            optimizer.zero_grad(set_to_none=True)
            logits = model.forward_logits(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            es_preds = []
            for s in range(0, Xe.shape[0], 2048):
                es_preds.append(model(Xe[s : s + 2048]).detach().cpu().numpy())
            p_es = np.concatenate(es_preds)
        pr_es = float(average_precision_score(y_es, p_es))
        if pr_es > best_pr + 1e-5:
            best_pr = pr_es
            best_ep = ep
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, best_ep, best_pr


def predict_rnn_fast(model: nn.Module, X: np.ndarray, device: torch.device, batch_size: int = 2048) -> np.ndarray:
    model.eval()
    Xt = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32)).unsqueeze(-1)
    out = np.empty(Xt.shape[0], dtype=np.float32)
    with torch.no_grad():
        for s in range(0, Xt.shape[0], batch_size):
            e = min(s + batch_size, Xt.shape[0])
            xb = Xt[s:e].to(device, non_blocking=(device.type == "cuda"))
            out[s:e] = model(xb).detach().cpu().numpy().astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# Generic CV Runner
# ---------------------------------------------------------------------------
def build_xgb(params: dict[str, Any], seed: int, use_cuda: bool) -> xgb.XGBClassifier:
    p = dict(params)
    p.setdefault("learning_rate", 0.05)
    p.setdefault("subsample", 0.8)
    p.setdefault("colsample_bytree", 0.8)
    p.setdefault("eval_metric", "aucpr")
    p.setdefault("tree_method", "hist")
    p["device"] = "cuda" if use_cuda else "cpu"
    p["random_state"] = seed
    p["n_jobs"] = -1
    p["early_stopping_rounds"] = 30
    return xgb.XGBClassifier(**p)


def smoteenn_fast(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    seed: int,
    use_cuda: bool,
    smote_ratio: float = 0.25,
    n_neighbors: int = 3,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Exact SMOTE + EditedNearestNeighbours (sampling_strategy='all', kind_sel='all').

    Uses chunked exact float32 Euclidean k-NN on CUDA when available to avoid Windows
    loky multiprocessing stalls in imblearn's CPU ENN over >200k rows.
    """
    X_sm, y_sm = SMOTE(sampling_strategy=smote_ratio, random_state=seed).fit_resample(X_fit, y_fit)
    if not use_cuda:
        enn = EditedNearestNeighbours(sampling_strategy="all", n_neighbors=n_neighbors, n_jobs=1)
        X_out, y_out = enn.fit_resample(X_sm, y_sm)
        return X_out.astype(np.float32), y_out.astype(np.int64), int(len(y_sm) - len(y_out))

    dev = torch.device("cuda")
    Xt = torch.from_numpy(np.ascontiguousarray(X_sm, dtype=np.float32)).to(dev)
    yt = torch.from_numpy(np.ascontiguousarray(y_sm, dtype=np.int64)).to(dev)
    n = Xt.shape[0]
    norms = (Xt * Xt).sum(dim=1)
    keep = torch.ones(n, dtype=torch.bool, device=dev)
    bs = 1024
    with torch.no_grad():
        for s in range(0, n, bs):
            e = min(s + bs, n)
            dists = norms[s:e, None] + norms[None, :] - 2.0 * (Xt[s:e] @ Xt.T)
            row_idx = torch.arange(e - s, device=dev)
            col_idx = torch.arange(s, e, device=dev)
            dists[row_idx, col_idx] = 1e12
            nn_idx = torch.topk(dists, k=n_neighbors, dim=1, largest=False).indices
            keep[s:e] = (yt[nn_idx] == yt[s:e, None]).all(dim=1)
    keep_np = keep.cpu().numpy()
    del Xt, yt, norms, keep
    torch.cuda.empty_cache()
    removed = int((~keep_np).sum())
    return X_sm[keep_np].astype(np.float32), y_sm[keep_np].astype(np.int64), removed


def run_xgb_cv(
    name: str,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    extra_dev: np.ndarray | None,
    splits: list[tuple[np.ndarray, np.ndarray]],
    params: dict[str, Any],
    use_cuda: bool,
    resampler_mode: str = "none",  # none | smote | smoteenn
    n_repeats_used: int = N_REPEATS,
) -> tuple[np.ndarray, float, float]:
    t0 = time.perf_counter()
    n = len(y_dev)
    oof_sum = np.zeros(n, dtype=np.float64)
    oof_cnt = np.zeros(n, dtype=np.int32)
    sizes = []

    for fi, (tr_idx, va_idx) in enumerate(splits):
        ft0 = time.perf_counter()
        seed = RANDOM_STATE + fi
        X_tr, y_tr = X_dev[tr_idx], y_dev[tr_idx]
        X_va = X_dev[va_idx]
        if extra_dev is not None:
            [X_tr, X_va], _ = append_scaled_extra(X_tr, extra_dev[tr_idx], (X_va, extra_dev[va_idx]))

        # Internal 10% early stopping split from tr_idx ONLY
        X_fit, X_es, y_fit, y_es = train_test_split(
            X_tr, y_tr, test_size=0.10, stratify=y_tr, random_state=seed
        )

        if resampler_mode == "smote":
            X_fit, y_fit = SMOTE(random_state=seed).fit_resample(X_fit, y_fit)
        elif resampler_mode == "smoteenn":
            X_fit, y_fit, removed = smoteenn_fast(X_fit, y_fit, seed=seed, use_cuda=use_cuda)
            print(
                f"    [{name}] fold {fi+1}/{len(splits)}: SMOTE-ENN kept={len(y_fit):,} removed={removed} "
                f"({time.perf_counter() - ft0:.1f}s)",
                flush=True,
            )

        clf = build_xgb(params, seed=seed, use_cuda=use_cuda)
        clf.fit(X_fit, y_fit, eval_set=[(X_es, y_es)], verbose=False)
        probs = clf.predict_proba(X_va)[:, 1]
        oof_sum[va_idx] += probs
        oof_cnt[va_idx] += 1
        if fi == 0:
            sizes.append(estimate_export_mb(clf, "xgb"))

    oof = oof_sum / np.maximum(oof_cnt, 1)
    dt = time.perf_counter() - t0
    est_mb = float(np.mean(sizes)) if sizes else 0.0
    print(f"  [{name}] {len(splits)} folds done in {dt:.1f}s | est_mb={est_mb:.3f}", flush=True)
    return oof, est_mb, dt


def run_lgbm_cv(
    name: str,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    extra_dev: np.ndarray | None,
    splits: list[tuple[np.ndarray, np.ndarray]],
    params: dict[str, Any],
) -> tuple[np.ndarray, float, float]:
    t0 = time.perf_counter()
    n = len(y_dev)
    oof_sum = np.zeros(n, dtype=np.float64)
    oof_cnt = np.zeros(n, dtype=np.int32)
    est_mb = 0.0

    for fi, (tr_idx, va_idx) in enumerate(splits):
        seed = RANDOM_STATE + fi
        X_tr, y_tr = X_dev[tr_idx], y_dev[tr_idx]
        X_va = X_dev[va_idx]
        if extra_dev is not None:
            [X_tr, X_va], _ = append_scaled_extra(X_tr, extra_dev[tr_idx], (X_va, extra_dev[va_idx]))

        X_fit, X_es, y_fit, y_es = train_test_split(
            X_tr, y_tr, test_size=0.10, stratify=y_tr, random_state=seed
        )
        p = dict(params)
        p["random_state"] = seed
        p["n_jobs"] = -1
        p["verbose"] = -1
        clf = lgb.LGBMClassifier(**p)
        clf.fit(
            X_fit,
            y_fit,
            eval_set=[(X_es, y_es)],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        oof_sum[va_idx] += clf.predict_proba(X_va)[:, 1]
        oof_cnt[va_idx] += 1
        if fi == 0:
            est_mb = estimate_export_mb(clf, "lgbm")

    oof = oof_sum / np.maximum(oof_cnt, 1)
    dt = time.perf_counter() - t0
    print(f"  [{name}] {len(splits)} folds done in {dt:.1f}s | est_mb={est_mb:.3f}", flush=True)
    return oof, est_mb, dt


def run_sklearn_cv(
    name: str,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    extra_dev: np.ndarray | None,
    splits: list[tuple[np.ndarray, np.ndarray]],
    make_clf,
    kind: str,
    resampler_mode: str = "none",
) -> tuple[np.ndarray, float, float]:
    t0 = time.perf_counter()
    n = len(y_dev)
    oof_sum = np.zeros(n, dtype=np.float64)
    oof_cnt = np.zeros(n, dtype=np.int32)
    est_mb = 0.0

    for fi, (tr_idx, va_idx) in enumerate(splits):
        ft0 = time.perf_counter()
        seed = RANDOM_STATE + fi
        X_tr, y_tr = X_dev[tr_idx], y_dev[tr_idx]
        X_va = X_dev[va_idx]
        if extra_dev is not None:
            [X_tr, X_va], _ = append_scaled_extra(X_tr, extra_dev[tr_idx], (X_va, extra_dev[va_idx]))

        if resampler_mode == "smote":
            X_tr, y_tr = SMOTE(random_state=seed).fit_resample(X_tr, y_tr)

        clf = make_clf(seed)
        clf.fit(X_tr, y_tr)
        oof_sum[va_idx] += clf.predict_proba(X_va)[:, 1]
        oof_cnt[va_idx] += 1
        if fi == 0:
            est_mb = estimate_export_mb(clf, kind)
        print(f"    [{name}] fold {fi+1}/{len(splits)} done ({time.perf_counter() - ft0:.1f}s)", flush=True)

    oof = oof_sum / np.maximum(oof_cnt, 1)
    dt = time.perf_counter() - t0
    print(f"  [{name}] {len(splits)} folds done in {dt:.1f}s | est_mb={est_mb:.3f}", flush=True)
    return oof, est_mb, dt


def run_lstm_gru_cv(
    name: str,
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    extra_dev: np.ndarray | None,
    splits: list[tuple[np.ndarray, np.ndarray]],
    device: torch.device,
    pos_weight: float = 15.0,
    max_epochs: int = 18,
    patience: int = 4,
) -> tuple[np.ndarray, float, float]:
    t0 = time.perf_counter()
    n = len(y_dev)
    oof_sum = np.zeros(n, dtype=np.float64)
    oof_cnt = np.zeros(n, dtype=np.int32)
    est_mb = 0.0

    for fi, (tr_idx, va_idx) in enumerate(splits):
        ft0 = time.perf_counter()
        seed = RANDOM_STATE + fi * 13
        X_tr, y_tr = X_dev[tr_idx], y_dev[tr_idx]
        X_va = X_dev[va_idx]
        if extra_dev is not None:
            [X_tr, X_va], _ = append_scaled_extra(X_tr, extra_dev[tr_idx], (X_va, extra_dev[va_idx]))

        X_fit, X_es, y_fit, y_es = train_test_split(
            X_tr, y_tr, test_size=0.10, stratify=y_tr, random_state=seed
        )
        lstm_m, ep_l, pr_l = train_rnn_es(
            "lstm", X_fit, y_fit, X_es, y_es, device=device,
            pos_weight=pos_weight, max_epochs=max_epochs, patience=patience, seed=seed
        )
        gru_m, ep_g, pr_g = train_rnn_es(
            "gru", X_fit, y_fit, X_es, y_es, device=device,
            pos_weight=pos_weight, max_epochs=max_epochs, patience=patience, seed=seed + 7
        )

        # Fit meta-learner on internal early-stopping slice only (va_idx remains 100% leak-free)
        es_l = predict_rnn_fast(lstm_m, X_es, device)
        es_g = predict_rnn_fast(gru_m, X_es, device)
        meta = LogisticRegression(random_state=seed)
        meta.fit(np.column_stack([es_l, es_g]), y_es)

        va_l = predict_rnn_fast(lstm_m, X_va, device)
        va_g = predict_rnn_fast(gru_m, X_va, device)
        va_p = meta.predict_proba(np.column_stack([va_l, va_g]))[:, 1]
        oof_sum[va_idx] += va_p
        oof_cnt[va_idx] += 1

        if fi == 0:
            est_mb = estimate_export_mb((lstm_m, gru_m, meta), "lstm_gru")
        print(
            f"    fold {fi+1}/{len(splits)}: LSTM ep={ep_l} (esPR={pr_l:.3f}) | "
            f"GRU ep={ep_g} (esPR={pr_g:.3f}) | {time.perf_counter() - ft0:.1f}s",
            flush=True,
        )

    oof = oof_sum / np.maximum(oof_cnt, 1)
    dt = time.perf_counter() - t0
    print(f"  [{name}] {len(splits)} folds done in {dt:.1f}s | est_mb={est_mb:.3f}", flush=True)
    return oof, est_mb, dt


# ---------------------------------------------------------------------------
# Stratified Bootstrap 95% CIs on Test Set
# ---------------------------------------------------------------------------
def bootstrap_test_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    amount_raw: np.ndarray,
    threshold: float,
    n_boot: int = BOOTSTRAP_N,
    seed: int = RANDOM_STATE,
) -> dict[str, tuple[float, float, float]]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    stats: dict[str, list[float]] = {
        "roc_auc": [],
        "pr_auc": [],
        "precision": [],
        "recall": [],
        "f1": [],
        "total_cost_eur": [],
    }
    for _ in range(n_boot):
        s_pos = rng.choice(pos_idx, size=n_pos, replace=True)
        s_neg = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([s_pos, s_neg])
        yb = y_true[idx]
        pb = probs[idx]
        ab = amount_raw[idx]
        yp = (pb >= threshold).astype(np.int64)
        tp = int(np.sum((yb == 1) & (yp == 1)))
        fp = int(np.sum((yb == 0) & (yp == 1)))
        fn = int(np.sum((yb == 1) & (yp == 0)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        cost = float(np.sum(ab[(yb == 1) & (yp == 0)]) + FP_COST_EUR * fp)

        stats["roc_auc"].append(float(roc_auc_score(yb, pb)))
        stats["pr_auc"].append(float(average_precision_score(yb, pb)))
        stats["precision"].append(prec)
        stats["recall"].append(rec)
        stats["f1"].append(f1)
        stats["total_cost_eur"].append(cost)

    pt = evaluate_probs_at_threshold(y_true, probs, amount_raw, threshold)
    pt_vals = {
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "precision": pt["precision"],
        "recall": pt["recall"],
        "f1": pt["f1"],
        "total_cost_eur": pt["total_cost_eur"],
    }
    out = {}
    for k, arr in stats.items():
        lo, hi = np.percentile(arr, [2.5, 97.5])
        out[k] = (pt_vals[k], float(lo), float(hi))
    return out


# ---------------------------------------------------------------------------
# Final Retrain Helpers (Full train+val)
# ---------------------------------------------------------------------------
def fit_final_candidate(
    cand: dict[str, Any],
    X_dev: np.ndarray,
    y_dev: np.ndarray,
    extra_dev: np.ndarray | None,
    X_test: np.ndarray,
    extra_test: np.ndarray | None,
    use_cuda: bool,
    device: torch.device,
    seed: int = RANDOM_STATE,
) -> tuple[Any, np.ndarray, StandardScaler | None, float]:
    """Fit winning candidate on full X_dev (train+val) and return (artifact, test_probs, ext_scaler, export_mb)."""
    ext_scaler = None
    X_tr, X_te = X_dev, X_test
    if extra_dev is not None and extra_test is not None:
        [X_tr, X_te], ext_scaler = append_scaled_extra(X_dev, extra_dev, (X_test, extra_test))

    ctype = cand["fit_type"]
    if ctype == "xgb":
        X_fit, X_es, y_fit, y_es = train_test_split(
            X_tr, y_dev, test_size=0.10, stratify=y_dev, random_state=seed
        )
        rm = cand.get("resampler_mode", "none")
        if rm == "smote":
            X_fit, y_fit = SMOTE(random_state=seed).fit_resample(X_fit, y_fit)
        elif rm == "smoteenn":
            X_fit, y_fit, _ = smoteenn_fast(X_fit, y_fit, seed=seed, use_cuda=use_cuda)
        clf = build_xgb(cand["params"], seed=seed, use_cuda=use_cuda)
        clf.fit(X_fit, y_fit, eval_set=[(X_es, y_es)], verbose=False)
        probs = clf.predict_proba(X_te)[:, 1]
        return clf, probs, ext_scaler, estimate_export_mb(clf, "xgb")

    if ctype == "lgbm":
        X_fit, X_es, y_fit, y_es = train_test_split(
            X_tr, y_dev, test_size=0.10, stratify=y_dev, random_state=seed
        )
        p = dict(cand["params"])
        p["random_state"] = seed
        p["n_jobs"] = -1
        p["verbose"] = -1
        clf = lgb.LGBMClassifier(**p)
        clf.fit(X_fit, y_fit, eval_set=[(X_es, y_es)], callbacks=[lgb.early_stopping(30, verbose=False)])
        probs = clf.predict_proba(X_te)[:, 1]
        return clf, probs, ext_scaler, estimate_export_mb(clf, "lgbm")

    if ctype == "rf":
        clf = cand["make_clf"](seed)
        clf.fit(X_tr, y_dev)
        probs = clf.predict_proba(X_te)[:, 1]
        return clf, probs, ext_scaler, estimate_export_mb(clf, "rf")

    if ctype == "mlp":
        X_fit, y_fit = X_tr, y_dev
        if cand.get("resampler_mode", "none") == "smote":
            X_fit, y_fit = SMOTE(random_state=seed).fit_resample(X_fit, y_fit)
        clf = cand["make_clf"](seed)
        clf.fit(X_fit, y_fit)
        probs = clf.predict_proba(X_te)[:, 1]
        return clf, probs, ext_scaler, estimate_export_mb(clf, "mlp")

    if ctype == "lstm_gru":
        X_fit, X_es, y_fit, y_es = train_test_split(
            X_tr, y_dev, test_size=0.10, stratify=y_dev, random_state=seed
        )
        lstm_m, ep_l, pr_l = train_rnn_es(
            "lstm", X_fit, y_fit, X_es, y_es, device=device,
            pos_weight=cand["params"]["pos_weight"],
            max_epochs=cand["params"]["max_epochs"],
            patience=cand["params"]["patience"],
            seed=seed,
        )
        gru_m, ep_g, pr_g = train_rnn_es(
            "gru", X_fit, y_fit, X_es, y_es, device=device,
            pos_weight=cand["params"]["pos_weight"],
            max_epochs=cand["params"]["max_epochs"],
            patience=cand["params"]["patience"],
            seed=seed + 7,
        )
        es_l = predict_rnn_fast(lstm_m, X_es, device)
        es_g = predict_rnn_fast(gru_m, X_es, device)
        meta = LogisticRegression(random_state=seed)
        meta.fit(np.column_stack([es_l, es_g]), y_es)
        te_l = predict_rnn_fast(lstm_m, X_te, device)
        te_g = predict_rnn_fast(gru_m, X_te, device)
        probs = meta.predict_proba(np.column_stack([te_l, te_g]))[:, 1]
        print(f"    [final LSTM+GRU] LSTM ep={ep_l} (esPR={pr_l:.4f}), GRU ep={ep_g} (esPR={pr_g:.4f})", flush=True)
        return (lstm_m, gru_m, meta), probs, ext_scaler, estimate_export_mb((lstm_m, gru_m, meta), "lstm_gru")

    raise ValueError(f"Unknown fit_type: {ctype}")


def save_artifact(artifact: Any, kind: str, prefix: Path) -> list[str]:
    prefix.parent.mkdir(parents=True, exist_ok=True)
    if kind == "lstm_gru":
        lstm_m, gru_m, meta = artifact
        p_l = prefix.with_name(prefix.name + "_lstm.pt")
        p_g = prefix.with_name(prefix.name + "_gru.pt")
        p_m = prefix.with_name(prefix.name + "_meta.joblib")
        torch.save(lstm_m.state_dict(), p_l)
        torch.save(gru_m.state_dict(), p_g)
        joblib.dump(meta, p_m)
        return [str(p_l), str(p_g), str(p_m)]
    p = prefix.with_name(prefix.name + ".joblib")
    joblib.dump(artifact, p)
    return [str(p)]


# ---------------------------------------------------------------------------
# Untouched Baseline Reference Test Evaluation
# ---------------------------------------------------------------------------
def eval_saved_baselines(
    X_test: np.ndarray, y_test: np.ndarray, amt_test: np.ndarray, device: torch.device
) -> list[dict[str, Any]]:
    refs = []
    # Paper A RF (SMOTE)
    rf_a_path = PROJECT_ROOT / "models" / "paper_a" / "paper_a_rf_smote.joblib"
    if rf_a_path.exists():
        p = joblib.load(rf_a_path).predict_proba(X_test)[:, 1]
        refs.append(("Baseline_PaperA_RF_SMOTE", p, rf_a_path.stat().st_size / (1024**2)))
    # Paper B Ensemble (SMOTE-ENN)
    pb_dir = PROJECT_ROOT / "models" / "paper_b"
    if (pb_dir / "lstm_smoteenn.pt").exists():
        lm = load_rnn_state("lstm", pb_dir / "lstm_smoteenn.pt", device=device)
        gm = load_rnn_state("gru", pb_dir / "gru_smoteenn.pt", device=device)
        mm = joblib.load(pb_dir / "meta_smoteenn.joblib")
        pl = predict_proba_rnn(lm, X_test, device=device)
        pg = predict_proba_rnn(gm, X_test, device=device)
        p = mm.predict_proba(np.column_stack([pl, pg]))[:, 1]
        sz = sum((pb_dir / fn).stat().st_size for fn in ["lstm_smoteenn.pt", "gru_smoteenn.pt", "meta_smoteenn.joblib"]) / (1024**2)
        refs.append(("Baseline_PaperB_Ensemble_SMOTEENN", p, sz))
    # Paper B Ensemble (Raw)
    if (pb_dir / "lstm_raw.pt").exists():
        lm = load_rnn_state("lstm", pb_dir / "lstm_raw.pt", device=device)
        gm = load_rnn_state("gru", pb_dir / "gru_raw.pt", device=device)
        mm = joblib.load(pb_dir / "meta_raw.joblib")
        pl = predict_proba_rnn(lm, X_test, device=device)
        pg = predict_proba_rnn(gm, X_test, device=device)
        p = mm.predict_proba(np.column_stack([pl, pg]))[:, 1]
        sz = sum((pb_dir / fn).stat().st_size for fn in ["lstm_raw.pt", "gru_raw.pt", "meta_raw.joblib"]) / (1024**2)
        refs.append(("Baseline_PaperB_Ensemble_Raw", p, sz))
    # Paper B RF (Raw)
    if (pb_dir / "rf_raw.joblib").exists():
        m = joblib.load(pb_dir / "rf_raw.joblib")
        p = m.predict_proba(X_test)[:, 1]
        sz = (pb_dir / "rf_raw.joblib").stat().st_size / (1024**2)
        refs.append(("Baseline_PaperB_RF_Raw", p, sz))

    out = []
    for name, probs, size_mb in refs:
        ev = evaluate_probs_at_threshold(y_test, probs, amt_test, 0.5)
        out.append({
            "name": name,
            "probs": probs,
            "size_mb": float(size_mb),
            "roc_auc": float(roc_auc_score(y_test, probs)),
            "pr_auc": float(average_precision_score(y_test, probs)),
            "brier": float(brier_score_loss(y_test, np.clip(probs, 1e-7, 1 - 1e-7))),
            **ev,
        })
    return out


# ---------------------------------------------------------------------------
# Selection Helper (Prec >= 0.90, lowest total cost; 2% near-tie -> smaller MB)
# ---------------------------------------------------------------------------
def select_winner(candidates: list[dict[str, Any]], label: str) -> dict[str, Any]:
    elig = [c for c in candidates if c["oof_metrics"]["eligible_p90"]]
    pool = elig if elig else candidates
    min_cost = min(c["oof_metrics"]["total_cost_p90"] for c in pool)
    near_ties = [c for c in pool if c["oof_metrics"]["total_cost_p90"] <= min_cost * 1.02]
    near_ties.sort(key=lambda c: (c["est_export_mb"], c["oof_metrics"]["total_cost_p90"]))
    winner = near_ties[0]
    status = "eligible (P>=0.90)" if elig else "FALLBACK (no P>=0.90)"
    print(
        f"[select] {label}: {winner['name']} [{status}] | "
        f"cost=€{winner['oof_metrics']['total_cost_p90']:.2f} "
        f"(min=€{min_cost:.2f}, near_ties={len(near_ties)}) | "
        f"est_mb={winner['est_export_mb']:.3f}",
        flush=True,
    )
    return winner


# ---------------------------------------------------------------------------
# OOF Cache & Preserved Completed Ablation Rows (--resume-completed)
# ---------------------------------------------------------------------------
OOF_CACHE_DIR = OUT_MODEL_DIR / "oof_cache"

# Verbatim 5x3 RepeatedStratifiedKFold results from completed run task-1600
# (identical splits.npz, random_state=42, 5 folds x 3 repeats on X_dev).
PRESERVED_COMPLETED_ROWS: list[dict[str, Any]] = [
    {"name": "XGB_Tuned_Top3", "category": "classical", "fit_type": "xgb", "resampler_mode": "none", "roc_auc": 0.9831, "pr_auc": 0.8464, "f1_best": 0.8590, "recall_at_p90": 0.8110, "recall_at_p95": 0.7536, "eligible_p90": True, "thr_min_cost_p90": 0.223, "total_cost_p90": 10722.0, "prec_at_p90_cost": 0.902, "total_cost_unconstrained": 10453.0, "est_export_mb": 0.226, "cv_time_s": 46.1},
    {"name": "XGB_Ablation_NoResamp", "category": "classical", "fit_type": "xgb", "resampler_mode": "none", "roc_auc": 0.9835, "pr_auc": 0.8595, "f1_best": 0.8679, "recall_at_p90": 0.8278, "recall_at_p95": 0.7632, "eligible_p90": True, "thr_min_cost_p90": 0.254, "total_cost_p90": 10421.0, "prec_at_p90_cost": 0.917, "total_cost_unconstrained": 9485.0, "est_export_mb": 0.127, "cv_time_s": 95.1},
    {"name": "XGB_Ablation_ClassWeight", "category": "classical", "fit_type": "xgb", "resampler_mode": "class_weight", "roc_auc": 0.9519, "pr_auc": 0.8310, "f1_best": 0.8604, "recall_at_p90": 0.8086, "recall_at_p95": 0.6053, "eligible_p90": True, "thr_min_cost_p90": 0.550, "total_cost_p90": 11153.0, "prec_at_p90_cost": 0.926, "total_cost_unconstrained": 10593.0, "est_export_mb": 0.075, "cv_time_s": 47.6},
    {"name": "XGB_Ablation_SMOTE", "category": "classical", "fit_type": "xgb", "resampler_mode": "smote", "roc_auc": 0.9680, "pr_auc": 0.7132, "f1_best": 0.7263, "recall_at_p90": 0.2010, "recall_at_p95": 0.1005, "eligible_p90": True, "thr_min_cost_p90": 0.905, "total_cost_p90": 40339.0, "prec_at_p90_cost": 0.913, "total_cost_unconstrained": 11471.0, "est_export_mb": 0.373, "cv_time_s": 31.3},
    {"name": "XGB_Ablation_SMOTEENN", "category": "classical", "fit_type": "xgb", "resampler_mode": "smoteenn", "roc_auc": 0.9700, "pr_auc": 0.7318, "f1_best": 0.7551, "recall_at_p90": 0.3301, "recall_at_p95": 0.0120, "eligible_p90": True, "thr_min_cost_p90": 0.630, "total_cost_p90": 32338.0, "prec_at_p90_cost": 0.902, "total_cost_unconstrained": 10894.0, "est_export_mb": 0.148, "cv_time_s": 284.8},
    {"name": "LGBM_Raw", "category": "optional_nonpaper", "fit_type": "lgbm", "resampler_mode": "none", "roc_auc": 0.9490, "pr_auc": 0.7934, "f1_best": 0.8056, "recall_at_p90": 0.6890, "recall_at_p95": 0.5933, "eligible_p90": True, "thr_min_cost_p90": 0.934, "total_cost_p90": 18272.0, "prec_at_p90_cost": 0.900, "total_cost_unconstrained": 11252.0, "est_export_mb": 0.005, "cv_time_s": 13.0},
    {"name": "LGBM_ClassWeight", "category": "optional_nonpaper", "fit_type": "lgbm", "resampler_mode": "class_weight", "roc_auc": 0.9636, "pr_auc": 0.7139, "f1_best": 0.7920, "recall_at_p90": 0.0000, "recall_at_p95": 0.0000, "eligible_p90": False, "thr_min_cost_p90": 0.667, "total_cost_p90": 11595.0, "prec_at_p90_cost": 0.687, "total_cost_unconstrained": 11595.0, "est_export_mb": 0.005, "cv_time_s": 12.6},
    {"name": "RF_300_BalancedSub", "category": "classical", "fit_type": "rf", "resampler_mode": "balanced_subsample", "roc_auc": 0.9806, "pr_auc": 0.8423, "f1_best": 0.8459, "recall_at_p90": 0.7895, "recall_at_p95": 0.6483, "eligible_p90": True, "thr_min_cost_p90": 0.590, "total_cost_p90": 14262.0, "prec_at_p90_cost": 0.909, "total_cost_unconstrained": 10686.0, "est_export_mb": 1.994, "cv_time_s": 1316.6},
    {"name": "Ref_PaperB_RF_Raw", "category": "reference", "fit_type": "rf", "resampler_mode": "none", "roc_auc": 0.9586, "pr_auc": 0.8488, "f1_best": 0.8678, "recall_at_p90": 0.8158, "recall_at_p95": 0.7943, "eligible_p90": True, "thr_min_cost_p90": 0.463, "total_cost_p90": 11185.0, "prec_at_p90_cost": 0.951, "total_cost_unconstrained": 10400.0, "est_export_mb": 0.791, "cv_time_s": 875.4},
    {"name": "MLP_SMOTE", "category": "neural", "fit_type": "mlp", "resampler_mode": "smote", "roc_auc": 0.9411, "pr_auc": 0.8280, "f1_best": 0.8479, "recall_at_p90": 0.7895, "recall_at_p95": 0.7368, "eligible_p90": True, "thr_min_cost_p90": 0.840, "total_cost_p90": 13078.0, "prec_at_p90_cost": 0.904, "total_cost_unconstrained": 10009.0, "est_export_mb": 0.063, "cv_time_s": 2814.5},
]


def cached_oof(name: str, compute_fn) -> tuple[np.ndarray, float, float]:
    OOF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cp = OOF_CACHE_DIR / f"{name}.npz"
    if cp.exists():
        d = np.load(cp)
        print(f"  [{name}] Loaded cached OOF from {cp.name} (est_mb={float(d['est_mb']):.3f})", flush=True)
        return d["oof"], float(d["est_mb"]), float(d["dt"])
    oof, est_mb, dt = compute_fn()
    np.savez_compressed(cp, oof=oof.astype(np.float64), est_mb=np.array(est_mb), dt=np.array(dt))
    return oof, est_mb, dt


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    resume_completed = "--resume-completed" in sys.argv
    t_all = time.perf_counter()
    device = get_device()
    use_cuda = device.type == "cuda"
    print(f"[improve] Device: {device} | CUDA={use_cuda} | LightGBM={HAS_LGBM} | resume_completed={resume_completed}", flush=True)

    splits_data = prepare_or_load_splits(force_rebuild=False)
    scaler: StandardScaler = joblib.load(SCALER_PATH)

    X_train, y_train = splits_data["X_train"], splits_data["y_train"]
    X_val, y_val = splits_data["X_val"], splits_data["y_val"]
    X_test, y_test = splits_data["X_test"], splits_data["y_test"]

    # Combine train + val ONLY for CV & model selection; keep test strictly locked!
    X_dev = np.vstack([X_train, X_val]).astype(np.float32)
    y_dev = np.concatenate([y_train, y_val]).astype(np.int64)

    t_dev, amt_dev = recover_raw_time_amount(X_dev, scaler)
    t_test, amt_test = recover_raw_time_amount(X_test, scaler)
    extra_dev_all = make_extra_features(t_dev, amt_dev)
    extra_test_all = make_extra_features(t_test, amt_test)

    neg_dev = int(np.sum(y_dev == 0))
    pos_dev = int(np.sum(y_dev == 1))
    full_spw = neg_dev / max(pos_dev, 1)
    print(
        f"[improve] Dev (train+val): {X_dev.shape}, fraud={pos_dev} ({100*pos_dev/len(y_dev):.4f}%), "
        f"full_spw={full_spw:.1f}, total_dev_fraud_amt=€{float(amt_dev[y_dev==1].sum()):,.2f}",
        flush=True,
    )
    print(
        f"[improve] Test (LOCKED):   {X_test.shape}, fraud={int(np.sum(y_test==1))}, "
        f"total_test_fraud_amt=€{float(amt_test[y_test==1].sum()):,.2f}",
        flush=True,
    )

    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=RANDOM_STATE)
    cv_splits = list(rskf.split(X_dev, y_dev))
    rep1_splits = cv_splits[:N_SPLITS]

    preserved_table_rows: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []

    def add_candidate(name: str, category: str, fit_type: str, params: dict[str, Any], oof: np.ndarray, est_mb: float, dt: float, resampler_mode: str = "none", make_clf=None):
        m = compute_oof_summary(y_dev, oof, amt_dev)
        candidates.append({
            "name": name,
            "category": category,
            "fit_type": fit_type,
            "params": params,
            "resampler_mode": resampler_mode,
            "make_clf": make_clf,
            "oof_probs": oof,
            "oof_metrics": m,
            "est_export_mb": est_mb,
            "cv_time_s": dt,
        })
        print(
            f"  => {name:<28} | ROC={m['roc_auc']:.4f} PR={m['pr_auc']:.4f} "
            f"F1*={m['f1_best']:.4f} R@90={m['recall_at_p90']:.4f} R@95={m['recall_at_p95']:.4f} "
            f"costP90=€{m['total_cost_p90']:.0f} (P={m['prec_at_p90_cost']:.3f}, thr={m['thr_min_cost_p90']:.3f}) "
            f"ucCost=€{m['total_cost_unconstrained']:.0f} MB~{est_mb:.2f}",
            flush=True,
        )

    make_mlp = lambda seed: MLPClassifier(
        hidden_layer_sizes=(128, 64), alpha=1e-3, early_stopping=True, n_iter_no_change=10, max_iter=200, random_state=seed
    )
    rnn_params = {"pos_weight": 15.0, "max_epochs": 18, "patience": 4}

    if resume_completed:
        print("\n[improve] === RESUME MODE: Preserving completed task-1600 5x3 CV ablations ===", flush=True)
        pr30, pr32, use_extra, n_features = 0.86089, 0.85989, False, 30
        extra_dev, extra_test = None, None
        top3_xgb = [
            {"params": {"n_estimators": 200, "max_depth": 6, "min_child_weight": 3, "reg_lambda": 1.0, "scale_pos_weight": 1.0}},
            {"params": {"n_estimators": 200, "max_depth": 6, "min_child_weight": 1, "reg_lambda": 3.0, "scale_pos_weight": 1.0}},
            {"params": {"n_estimators": 400, "max_depth": 6, "min_child_weight": 1, "reg_lambda": 10.0, "scale_pos_weight": 1.0}},
        ]
        xgb_trials = [{"trial": i} for i in range(1, 21)]
        preserved_table_rows = list(PRESERVED_COMPLETED_ROWS)

        print(f"[improve] FE check (preserved): 30 feats={pr30:.5f} vs 32 feats={pr32:.5f} -> KEEP_EXTRA=False", flush=True)
        print("\n[improve] === Computing/Caching OOF for Paper A & Paper B Final Contenders ===", flush=True)
        for rank, tr in enumerate(top3_xgb[:2], start=1):
            nm = f"XGB_Tuned_Top{rank}"
            oof, emb, dt = cached_oof(nm, lambda p=tr["params"], n_=nm: run_xgb_cv(n_, X_dev, y_dev, extra_dev, cv_splits, p, use_cuda))
            add_candidate(nm, "classical", "xgb", tr["params"], oof, emb, dt)

        oof_mlp, emb_mlp, dt_mlp = cached_oof("MLP_Raw", lambda: run_sklearn_cv("MLP_Raw", X_dev, y_dev, extra_dev, cv_splits, make_mlp, "mlp"))
        add_candidate("MLP_Raw", "neural", "mlp", {"hidden_layer_sizes": [128, 64], "alpha": 1e-3}, oof_mlp, emb_mlp, dt_mlp, make_clf=make_mlp)

        oof_rnn, emb_rnn, dt_rnn = cached_oof("Neural_LSTM_GRU_Weighted", lambda: run_lstm_gru_cv("Neural_LSTM_GRU_Weighted", X_dev, y_dev, extra_dev, cv_splits, device=device, **rnn_params))
        add_candidate("Neural_LSTM_GRU_Weighted", "neural", "lstm_gru", rnn_params, oof_rnn, emb_rnn, dt_rnn)
    else:
        # ------------------------------------------------------------------
        # STEP 1: Feature Engineering Ablation (30 vs 32 features on 5x3 CV)
        # ------------------------------------------------------------------
        print("\n[improve] === STEP 1: Feature Engineering Test (30 vs 32 features) ===", flush=True)
        fe_params = {"n_estimators": 300, "max_depth": 5, "min_child_weight": 3, "reg_lambda": 3.0, "scale_pos_weight": 1.0}
        oof_30, _, dt30 = run_xgb_cv("FE_Ref_30", X_dev, y_dev, None, cv_splits, fe_params, use_cuda)
        oof_32, _, dt32 = run_xgb_cv("FE_Ref_32", X_dev, y_dev, extra_dev_all, cv_splits, fe_params, use_cuda)
        pr30 = float(average_precision_score(y_dev, oof_30))
        pr32 = float(average_precision_score(y_dev, oof_32))
        use_extra = pr32 > pr30
        print(
            f"[improve] Feature check OOF PR-AUC: 30 feats={pr30:.5f} | 32 feats (+log1p(Amount), +hour)={pr32:.5f} "
            f"| delta={pr32-pr30:+.5f} -> KEEP_EXTRA={use_extra}",
            flush=True,
        )
        extra_dev = extra_dev_all if use_extra else None
        extra_test = extra_test_all if use_extra else None
        n_features = 32 if use_extra else 30

        # ------------------------------------------------------------------
        # STEP 2: XGBoost 20-Trial Random Search (Screen on rep-1 5-fold CV)
        # ------------------------------------------------------------------
        print("\n[improve] === STEP 2: XGBoost 20-Trial Random Search (repeat-1 5-fold screen) ===", flush=True)
        rng = random.Random(RANDOM_STATE)
        spw_choices = [1.0, 10.0, 25.0, 100.0, round(full_spw, 1)]
        xgb_trials: list[dict[str, Any]] = []
        seen_cfgs = set()
        seed_trials = [
            {"n_estimators": 300, "max_depth": 4, "min_child_weight": 3, "reg_lambda": 3.0, "scale_pos_weight": 1.0},
            {"n_estimators": 400, "max_depth": 5, "min_child_weight": 3, "reg_lambda": 3.0, "scale_pos_weight": 10.0},
            {"n_estimators": 300, "max_depth": 6, "min_child_weight": 5, "reg_lambda": 10.0, "scale_pos_weight": 25.0},
            {"n_estimators": 500, "max_depth": 4, "min_child_weight": 5, "reg_lambda": 10.0, "scale_pos_weight": 100.0},
            {"n_estimators": 300, "max_depth": 5, "min_child_weight": 1, "reg_lambda": 1.0, "scale_pos_weight": round(full_spw, 1)},
        ]
        for cfg in seed_trials:
            key = tuple(sorted(cfg.items()))
            seen_cfgs.add(key)
            xgb_trials.append(cfg)
        while len(xgb_trials) < 20:
            cfg = {
                "n_estimators": rng.choice([200, 300, 400, 500]),
                "max_depth": rng.choice([4, 5, 6]),
                "min_child_weight": rng.choice([1, 3, 5]),
                "reg_lambda": rng.choice([1.0, 3.0, 10.0]),
                "scale_pos_weight": rng.choice(spw_choices),
            }
            key = tuple(sorted(cfg.items()))
            if key not in seen_cfgs:
                seen_cfgs.add(key)
                xgb_trials.append(cfg)

        screen_rows = []
        for ti, cfg in enumerate(xgb_trials, start=1):
            oof_s, est_mb, dt = run_xgb_cv(
                f"XGB_Screen_{ti:02d}", X_dev, y_dev, extra_dev, rep1_splits, cfg, use_cuda
            )
            m = compute_oof_summary(y_dev, oof_s, amt_dev)
            screen_rows.append({"trial": ti, "params": cfg, "oof_metrics": m, "est_export_mb": est_mb, "time_s": dt})
            print(
                f"    T{ti:02d} {cfg} -> PR={m['pr_auc']:.4f} ROC={m['roc_auc']:.4f} "
                f"costP90=€{m['total_cost_p90']:.0f} elig={m['eligible_p90']}",
                flush=True,
            )

        screen_sorted = sorted(
            screen_rows,
            key=lambda r: (0 if r["oof_metrics"]["eligible_p90"] else 1, r["oof_metrics"]["total_cost_p90"], -r["oof_metrics"]["pr_auc"]),
        )
        top3_xgb = screen_sorted[:3]
        best_xgb_cfg = top3_xgb[0]["params"]
        best_xgb_spw = best_xgb_cfg["scale_pos_weight"]
        print(f"[improve] Top 3 XGBoost configs selected for full 5x3 CV: {[r['params'] for r in top3_xgb]}", flush=True)

        print("\n[improve] === STEP 3: Full 5x3 RepeatedStratifiedKFold Evaluation ===", flush=True)
        for rank, tr in enumerate(top3_xgb, start=1):
            nm = f"XGB_Tuned_Top{rank}"
            oof, emb, dt = cached_oof(nm, lambda p=tr["params"], n_=nm: run_xgb_cv(n_, X_dev, y_dev, extra_dev, cv_splits, p, use_cuda))
            add_candidate(nm, "classical", "xgb", tr["params"], oof, emb, dt)

        base_arch = {k: v for k, v in best_xgb_cfg.items() if k != "scale_pos_weight"}
        ablation_specs = [
            ("XGB_Ablation_NoResamp", {**base_arch, "scale_pos_weight": 1.0}, "none"),
            ("XGB_Ablation_ClassWeight", {**base_arch, "scale_pos_weight": best_xgb_spw if best_xgb_spw > 1.0 else 10.0}, "none"),
            ("XGB_Ablation_SMOTE", {**base_arch, "scale_pos_weight": 1.0}, "smote"),
            ("XGB_Ablation_SMOTEENN", {**base_arch, "scale_pos_weight": 1.0}, "smoteenn"),
        ]
        for aname, aparams, rmode in ablation_specs:
            oof, emb, dt = cached_oof(aname, lambda n_=aname, p=aparams, r=rmode: run_xgb_cv(n_, X_dev, y_dev, extra_dev, cv_splits, p, use_cuda, resampler_mode=r))
            add_candidate(aname, "classical", "xgb", aparams, oof, emb, dt, resampler_mode=rmode)

        if HAS_LGBM:
            lgb_raw_p = {"n_estimators": 400, "max_depth": 6, "num_leaves": 31, "learning_rate": 0.05, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8}
            oof, emb, dt = cached_oof("LGBM_Raw", lambda: run_lgbm_cv("LGBM_Raw", X_dev, y_dev, extra_dev, cv_splits, lgb_raw_p))
            add_candidate("LGBM_Raw", "optional_nonpaper", "lgbm", lgb_raw_p, oof, emb, dt)

            lgb_cw_p = {**lgb_raw_p, "scale_pos_weight": 10.0}
            oof, emb, dt = cached_oof("LGBM_ClassWeight", lambda: run_lgbm_cv("LGBM_ClassWeight", X_dev, y_dev, extra_dev, cv_splits, lgb_cw_p))
            add_candidate("LGBM_ClassWeight", "optional_nonpaper", "lgbm", lgb_cw_p, oof, emb, dt)

        make_rf_bal = lambda seed: RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample", max_depth=12, min_samples_leaf=4, max_features="sqrt", n_jobs=-1, random_state=seed
        )
        oof, emb, dt = cached_oof("RF_300_BalancedSub", lambda: run_sklearn_cv("RF_300_BalancedSub", X_dev, y_dev, extra_dev, cv_splits, make_rf_bal, "rf"))
        add_candidate("RF_300_BalancedSub", "classical", "rf", {"n_estimators": 300, "max_depth": 12, "min_samples_leaf": 4, "class_weight": "balanced_subsample"}, oof, emb, dt, make_clf=make_rf_bal)

        make_rf_ref = lambda seed: RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=seed)
        oof, emb, dt = cached_oof("Ref_PaperB_RF_Raw", lambda: run_sklearn_cv("Ref_PaperB_RF_Raw", X_dev, y_dev, extra_dev, cv_splits, make_rf_ref, "rf"))
        add_candidate("Ref_PaperB_RF_Raw", "reference", "rf", {"n_estimators": 100}, oof, emb, dt, make_clf=make_rf_ref)

        oof, emb, dt = cached_oof("MLP_Raw", lambda: run_sklearn_cv("MLP_Raw", X_dev, y_dev, extra_dev, cv_splits, make_mlp, "mlp"))
        add_candidate("MLP_Raw", "neural", "mlp", {"hidden_layer_sizes": [128, 64], "alpha": 1e-3}, oof, emb, dt, make_clf=make_mlp)

        oof, emb, dt = cached_oof("MLP_SMOTE", lambda: run_sklearn_cv("MLP_SMOTE", X_dev, y_dev, extra_dev, cv_splits, make_mlp, "mlp", resampler_mode="smote"))
        add_candidate("MLP_SMOTE", "neural", "mlp", {"hidden_layer_sizes": [128, 64], "alpha": 1e-3}, oof, emb, dt, resampler_mode="smote", make_clf=make_mlp)

        oof, emb, dt = cached_oof("Neural_LSTM_GRU_Weighted", lambda: run_lstm_gru_cv("Neural_LSTM_GRU_Weighted", X_dev, y_dev, extra_dev, cv_splits, device=device, **rnn_params))
        add_candidate("Neural_LSTM_GRU_Weighted", "neural", "lstm_gru", rnn_params, oof, emb, dt)

    # ------------------------------------------------------------------
    # STEP 4: Selection of A (Classical), B (Neural), and C (Chief Soft-Vote)
    # ------------------------------------------------------------------
    print("\n[improve] === STEP 4: Winner Selection (OOF Prec>=0.90, Min Cost, 2% Tie -> Smaller MB) ===", flush=True)
    classical_pool = [c for c in candidates if c["category"] == "classical"]
    neural_pool = [c for c in candidates if c["category"] == "neural"]

    win_a = select_winner(classical_pool, "Model A (Classical)")
    win_b = select_winner(neural_pool, "Model B (Neural)")

    # Chief: Soft-voting ensemble of best 3 diverse candidates (top 2 distinct classical + best neural if eligible)
    def _family_key(c: dict[str, Any]) -> str:
        if c["fit_type"] == "xgb":
            return f"xgb_{c['resampler_mode']}"
        return f"{c['fit_type']}_{c['resampler_mode']}"

    elig_all = sorted(
        [c for c in candidates if c["category"] in ("classical", "neural") and c["oof_metrics"]["eligible_p90"]],
        key=lambda c: c["oof_metrics"]["total_cost_p90"],
    )
    chief_members: list[dict[str, Any]] = []
    seen_fams = set()
    # Start with winner A and winner B if eligible to guarantee classical + neural diversity
    for w in (win_a, win_b):
        if w["oof_metrics"]["eligible_p90"] and w["name"] not in [m["name"] for m in chief_members]:
            chief_members.append(w)
            seen_fams.add(_family_key(w))
    for c in elig_all:
        if len(chief_members) >= 3:
            break
        if c["name"] in [m["name"] for m in chief_members]:
            continue
        if _family_key(c) not in seen_fams:
            chief_members.append(c)
            seen_fams.add(_family_key(c))
    # Fill remaining slot if fewer than 3 unique families
    for c in elig_all:
        if len(chief_members) >= 3:
            break
        if c["name"] not in [m["name"] for m in chief_members]:
            chief_members.append(c)
    if len(chief_members) < 3:
        fallback_all = sorted(
            [c for c in candidates if c["category"] in ("classical", "neural")],
            key=lambda c: c["oof_metrics"]["total_cost_p90"],
        )
        for c in fallback_all:
            if len(chief_members) >= 3:
                break
            if c["name"] not in [m["name"] for m in chief_members]:
                chief_members.append(c)

    chief_oof = np.mean([m["oof_probs"] for m in chief_members], axis=0)
    chief_est_mb = float(sum(m["est_export_mb"] for m in chief_members))
    chief_m = compute_oof_summary(y_dev, chief_oof, amt_dev)
    win_c = {
        "name": "Chief_SoftVote",
        "category": "ensemble",
        "fit_type": "soft_vote",
        "members": [m["name"] for m in chief_members],
        "oof_probs": chief_oof,
        "oof_metrics": chief_m,
        "est_export_mb": chief_est_mb,
        "cv_time_s": 0.0,
    }
    candidates.append(win_c)
    print(
        f"[select] Model C (Chief): {win_c['members']} | ROC={chief_m['roc_auc']:.4f} "
        f"PR={chief_m['pr_auc']:.4f} F1*={chief_m['f1_best']:.4f} "
        f"costP90=€{chief_m['total_cost_p90']:.0f} (P={chief_m['prec_at_p90_cost']:.3f}, thr={chief_m['thr_min_cost_p90']:.3f}) "
        f"est_mb={chief_est_mb:.3f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STEP 5: Final Retrain on train+val, Isotonic Calibration, SINGLE Test Eval
    # ------------------------------------------------------------------
    print("\n[improve] === STEP 5: Final Retrain (train+val), Calibration & Single Test Evaluation ===", flush=True)
    OUT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    fitted_cache: dict[str, tuple[Any, np.ndarray, StandardScaler | None, float]] = {}

    for m in [win_a, win_b] + chief_members:
        if m["name"] in fitted_cache:
            continue
        print(f"  [retrain] Fitting {m['name']} on full train+val ({len(y_dev):,} rows) ...", flush=True)
        art, te_probs, ext_sc, actual_est_mb = fit_final_candidate(
            m, X_dev, y_dev, extra_dev, X_test, extra_test, use_cuda=use_cuda, device=device, seed=RANDOM_STATE
        )
        fitted_cache[m["name"]] = (art, te_probs, ext_sc, actual_est_mb)

    # Save winner artifacts
    saved_files: dict[str, list[str]] = {}
    saved_files["model_a"] = save_artifact(fitted_cache[win_a["name"]][0], win_a["fit_type"], OUT_MODEL_DIR / "model_a")
    saved_files["model_b"] = save_artifact(fitted_cache[win_b["name"]][0], win_b["fit_type"], OUT_MODEL_DIR / "model_b")
    for idx_m, m in enumerate(chief_members, start=1):
        saved_files[f"chief_member_{idx_m}_{m['name']}"] = save_artifact(
            fitted_cache[m["name"]][0], m["fit_type"], OUT_MODEL_DIR / "chief_members" / f"m{idx_m}_{m['name']}"
        )
    if use_extra and fitted_cache[win_a["name"]][2] is not None:
        joblib.dump(fitted_cache[win_a["name"]][2], OUT_MODEL_DIR / "extra_scaler.joblib")

    test_probs_a = fitted_cache[win_a["name"]][1]
    test_probs_b = fitted_cache[win_b["name"]][1]
    test_probs_c = np.mean([fitted_cache[m["name"]][1] for m in chief_members], axis=0)

    # Isotonic calibration fit strictly on OOF predictions
    calibrators = {}
    final_winners = [
        ("A_Classical", win_a, test_probs_a),
        ("B_Neural", win_b, test_probs_b),
        ("C_Chief_Ensemble", win_c, test_probs_c),
    ]

    test_eval_rows = []
    ci_rows = []
    brier_summary = []
    cal_info = {}

    for role, w, te_p in final_winners:
        oof_p = np.clip(w["oof_probs"], 1e-7, 1.0 - 1e-7)
        te_p_clip = np.clip(te_p, 1e-7, 1.0 - 1e-7)
        iso = IsotonicRegression(out_of_bounds="clip")
        iso.fit(oof_p, y_dev)
        calibrators[role] = iso

        oof_cal = np.clip(iso.transform(oof_p), 1e-7, 1.0 - 1e-7)
        te_cal = np.clip(iso.transform(te_p_clip), 1e-7, 1.0 - 1e-7)
        oof_cal_m = compute_oof_summary(y_dev, oof_cal, amt_dev)

        brier_oof_before = float(brier_score_loss(y_dev, oof_p))
        brier_oof_after = float(brier_score_loss(y_dev, oof_cal))
        brier_te_before = float(brier_score_loss(y_test, te_p_clip))
        brier_te_after = float(brier_score_loss(y_test, te_cal))
        brier_summary.append({
            "role": role,
            "name": w["name"],
            "brier_oof_before": brier_oof_before,
            "brier_oof_after": brier_oof_after,
            "brier_test_before": brier_te_before,
            "brier_test_after": brier_te_after,
        })

        thr_cost = w["oof_metrics"]["thr_min_cost_p90"]
        thr_f1 = w["oof_metrics"]["thr_max_f1"]
        thr_cost_cal = oof_cal_m["thr_min_cost_p90"]
        cal_info[role] = {
            "thr_min_cost_p90": thr_cost,
            "thr_max_f1": thr_f1,
            "thr_min_cost_cal": thr_cost_cal,
            "brier_test_before": brier_te_before,
            "brier_test_after": brier_te_after,
        }

        roc_te = float(roc_auc_score(y_test, te_p_clip))
        pr_te = float(average_precision_score(y_test, te_p_clip))

        for mode_label, thr_val, p_eval in [
            ("tuned_min_cost_raw", thr_cost, te_p_clip),
            ("tuned_max_f1_raw", thr_f1, te_p_clip),
            ("default_0.5_raw", 0.5, te_p_clip),
            ("tuned_min_cost_isotonic", thr_cost_cal, te_cal),
        ]:
            ev = evaluate_probs_at_threshold(y_test, p_eval, amt_test, thr_val)
            test_eval_rows.append({
                "role": role,
                "model": w["name"],
                "eval_mode": mode_label,
                "roc_auc": float(roc_auc_score(y_test, p_eval)),
                "pr_auc": float(average_precision_score(y_test, p_eval)),
                "brier": float(brier_score_loss(y_test, p_eval)),
                **ev,
            })

        # 95% stratified bootstrap CI at tuned_min_cost_raw and default_0.5_raw
        ci_tuned = bootstrap_test_ci(y_test, te_p_clip, amt_test, thr_cost)
        for mk, (pt, lo, hi) in ci_tuned.items():
            ci_rows.append({
                "model": f"{role} ({w['name']})",
                "threshold": thr_cost,
                "mode": "tuned_min_cost",
                "metric": mk,
                "point": pt,
                "ci95_low": lo,
                "ci95_high": hi,
                "brier_before": brier_te_before,
                "brier_after": brier_te_after,
            })

        ev_main = evaluate_probs_at_threshold(y_test, te_p_clip, amt_test, thr_cost)
        print(
            f"  [TEST] {role} ({w['name']}) @ thr={thr_cost:.4f} | ROC={roc_te:.4f} PR={pr_te:.4f} "
            f"P={ev_main['precision']:.4f} R={ev_main['recall']:.4f} F1={ev_main['f1']:.4f} "
            f"TP={ev_main['tp']} FP={ev_main['fp']} FN={ev_main['fn']} Cost=€{ev_main['total_cost_eur']:.2f} "
            f"| Brier {brier_te_before:.5f}->{brier_te_after:.5f}",
            flush=True,
        )

    joblib.dump(calibrators, OUT_MODEL_DIR / "calibrators.joblib")

    # Baseline reference test evaluation (untouched saved models)
    baseline_refs = eval_saved_baselines(X_test, y_test, amt_test, device)
    for br in baseline_refs:
        test_eval_rows.append({
            "role": "Baseline_Ref",
            "model": br["name"],
            "eval_mode": "baseline_0.5",
            "roc_auc": br["roc_auc"],
            "pr_auc": br["pr_auc"],
            "brier": br["brier"],
            "threshold": br["threshold"],
            "precision": br["precision"],
            "recall": br["recall"],
            "f1": br["f1"],
            "specificity": br["specificity"],
            "tp": br["tp"],
            "fp": br["fp"],
            "fn": br["fn"],
            "tn": br["tn"],
            "total_cost_eur": br["total_cost_eur"],
        })
        ci_b = bootstrap_test_ci(y_test, br["probs"], amt_test, 0.5)
        for mk, (pt, lo, hi) in ci_b.items():
            ci_rows.append({
                "model": br["name"],
                "threshold": 0.5,
                "mode": "baseline_0.5",
                "metric": mk,
                "point": pt,
                "ci95_low": lo,
                "ci95_high": hi,
                "brier_before": br["brier"],
                "brier_after": np.nan,
            })

    # ------------------------------------------------------------------
    # STEP 6: Save CSVs, Summary JSON & Markdown Report
    # ------------------------------------------------------------------
    cv_table_rows = []
    for c in candidates:
        m = c["oof_metrics"]
        cv_table_rows.append({
            "split_type": "OOF_5x3_CV",
            "name": c["name"],
            "category": c["category"],
            "fit_type": c["fit_type"],
            "resampler": c.get("resampler_mode", "soft_vote"),
            "n_features": n_features,
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
            "brier": m["brier"],
            "f1_best": m["f1_best"],
            "thr_max_f1": m["thr_max_f1"],
            "recall_at_p90": m["recall_at_p90"],
            "recall_at_p95": m["recall_at_p95"],
            "eligible_p90": m["eligible_p90"],
            "thr_min_cost_p90": m["thr_min_cost_p90"],
            "total_cost_p90_eur": m["total_cost_p90"],
            "prec_at_p90_cost": m["prec_at_p90_cost"],
            "rec_at_p90_cost": m["rec_at_p90_cost"],
            "f1_at_p90_cost": m["f1_at_p90_cost"],
            "thr_min_cost_uc": m["thr_min_cost_unconstrained"],
            "total_cost_uc_eur": m["total_cost_unconstrained"],
            "prec_at_uc_cost": m["prec_at_uc_cost"],
            "est_export_mb": c["est_export_mb"],
            "cv_time_s": c["cv_time_s"],
        })
    for pr_row in preserved_table_rows:
        cv_table_rows.append({
            "split_type": "OOF_5x3_CV_PRESERVED",
            "name": pr_row["name"],
            "category": pr_row["category"],
            "fit_type": pr_row["fit_type"],
            "resampler": pr_row["resampler_mode"],
            "n_features": n_features,
            "roc_auc": pr_row["roc_auc"],
            "pr_auc": pr_row["pr_auc"],
            "brier": np.nan,
            "f1_best": pr_row["f1_best"],
            "thr_max_f1": np.nan,
            "recall_at_p90": pr_row["recall_at_p90"],
            "recall_at_p95": pr_row["recall_at_p95"],
            "eligible_p90": pr_row["eligible_p90"],
            "thr_min_cost_p90": pr_row["thr_min_cost_p90"],
            "total_cost_p90_eur": pr_row["total_cost_p90"],
            "prec_at_p90_cost": pr_row["prec_at_p90_cost"],
            "rec_at_p90_cost": np.nan,
            "f1_at_p90_cost": np.nan,
            "thr_min_cost_uc": np.nan,
            "total_cost_uc_eur": pr_row["total_cost_unconstrained"],
            "prec_at_uc_cost": np.nan,
            "est_export_mb": pr_row["est_export_mb"],
            "cv_time_s": pr_row["cv_time_s"],
        })

    OUT_METRICS_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cv_table_rows + [
        {
            "split_type": f"TEST_{r['eval_mode']}",
            "name": f"{r['role']}:{r['model']}",
            "category": r["role"],
            "fit_type": "",
            "resampler": "",
            "n_features": n_features,
            "roc_auc": r["roc_auc"],
            "pr_auc": r["pr_auc"],
            "brier": r["brier"],
            "f1_best": r["f1"],
            "thr_max_f1": r["threshold"],
            "recall_at_p90": np.nan,
            "recall_at_p95": np.nan,
            "eligible_p90": r["precision"] >= 0.90,
            "thr_min_cost_p90": r["threshold"],
            "total_cost_p90_eur": r["total_cost_eur"],
            "prec_at_p90_cost": r["precision"],
            "rec_at_p90_cost": r["recall"],
            "f1_at_p90_cost": r["f1"],
            "thr_min_cost_uc": np.nan,
            "total_cost_uc_eur": np.nan,
            "prec_at_uc_cost": np.nan,
            "est_export_mb": np.nan,
            "cv_time_s": np.nan,
            "tp": r["tp"],
            "fp": r["fp"],
            "fn": r["fn"],
            "tn": r["tn"],
            "specificity": r["specificity"],
        }
        for r in test_eval_rows
    ]).to_csv(OUT_METRICS_CSV, index=False)

    pd.DataFrame(ci_rows).to_csv(OUT_CI_CSV, index=False)

    summary_json = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": str(device),
        "lightgbm_installed": HAS_LGBM,
        "use_extra_features": use_extra,
        "fe_pr_auc_30": pr30,
        "fe_pr_auc_32": pr32,
        "n_features": n_features,
        "fp_cost_eur": FP_COST_EUR,
        "min_prec_rule": MIN_PREC_RULE,
        "xgb_top3_configs": [r["params"] for r in top3_xgb],
        "xgb_screen_count": len(xgb_trials),
        "winners": {
            "A_Classical": {
                "name": win_a["name"],
                "fit_type": win_a["fit_type"],
                "params": win_a["params"],
                "resampler_mode": win_a.get("resampler_mode", "none"),
                "est_export_mb": fitted_cache[win_a["name"]][3],
                "thresholds": cal_info["A_Classical"],
            },
            "B_Neural": {
                "name": win_b["name"],
                "fit_type": win_b["fit_type"],
                "params": win_b["params"],
                "resampler_mode": win_b.get("resampler_mode", "none"),
                "est_export_mb": fitted_cache[win_b["name"]][3],
                "thresholds": cal_info["B_Neural"],
            },
            "C_Chief_Ensemble": {
                "name": win_c["name"],
                "members": win_c["members"],
                "est_export_mb": float(sum(fitted_cache[m["name"]][3] for m in chief_members)),
                "thresholds": cal_info["C_Chief_Ensemble"],
            },
        },
        "total_est_export_mb_unique": float(
            sum(v[3] for v in fitted_cache.values())
        ),
        "saved_files": saved_files,
        "brier_summary": brier_summary,
        "test_eval_rows": test_eval_rows,
        "elapsed_s": time.perf_counter() - t_all,
    }
    (OUT_MODEL_DIR / "improve_summary.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    # Build readable Markdown report
    lines = [
        "# Improvement Report — Part 1 (Banque Européenne 3D Upgrade)",
        "",
        f"- **Dev set (train+val)**: `{X_dev.shape[0]:,}` rows, `{pos_dev}` frauds (`{100*pos_dev/len(y_dev):.4f}%`), total fraud amount `€{float(amt_dev[y_dev==1].sum()):,.2f}`",
        f"- **Test set (touched once at end)**: `{X_test.shape[0]:,}` rows, `{int(np.sum(y_test==1))}` frauds, total fraud amount `€{float(amt_test[y_test==1].sum()):,.2f}`",
        f"- **CV protocol**: `RepeatedStratifiedKFold(n_splits={N_SPLITS}, n_repeats={N_REPEATS}, random_state={RANDOM_STATE})` (15 folds, OOF averaged across 3 repeats)",
        f"- **Cost formula**: `sum(Amount of missed frauds) + €{FP_COST_EUR:.0f} × false positives`",
        f"- **Selection rule**: OOF precision `>= {MIN_PREC_RULE:.2f}`, then lowest total cost; near-ties within `2%` prefer smaller exported model",
        f"- **LightGBM installed**: `{HAS_LGBM}` | **Device**: `{device}` | **Elapsed**: `{time.perf_counter()-t_all:.1f}s`",
        "",
        "## 1. Feature Engineering Test (`log1p(Amount)`, `hour`)",
        f"- 30 features (`Time, V1..V28, Amount`): OOF PR-AUC = **`{pr30:.5f}`**",
        f"- 32 features (`+ log1p(Amount), + hour`): OOF PR-AUC = **`{pr32:.5f}`** (`{pr32-pr30:+.5f}`)",
        f"- **Decision**: `KEEP_EXTRA = {use_extra}` (final feature count = `{n_features}`)",
        "",
        "## 2. OOF CV Candidate Table (`5 × 3` RepeatedStratifiedKFold)",
        "| Candidate | Cat. | ROC-AUC | PR-AUC | Max F1 | R@P≥0.90 | R@P≥0.95 | P≥0.90? | Thr(Cost) | Cost@P90 (€) | P | R | Unconstr. Cost (€) | Est MB |",
        "|---|---|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|",
    ]
    all_md_rows = []
    for c in candidates:
        m = c["oof_metrics"]
        all_md_rows.append({
            "name": c["name"], "category": c["category"], "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"],
            "f1_best": m["f1_best"], "recall_at_p90": m["recall_at_p90"], "recall_at_p95": m["recall_at_p95"],
            "eligible_p90": m["eligible_p90"], "thr_min_cost_p90": m["thr_min_cost_p90"], "total_cost_p90": m["total_cost_p90"],
            "prec_at_p90_cost": m["prec_at_p90_cost"], "rec_str": f"{m['rec_at_p90_cost']:.3f}",
            "total_cost_unconstrained": m["total_cost_unconstrained"], "est_export_mb": c["est_export_mb"],
        })
    for pr_row in preserved_table_rows:
        all_md_rows.append({
            "name": pr_row["name"] + " *(CV)*", "category": pr_row["category"], "roc_auc": pr_row["roc_auc"], "pr_auc": pr_row["pr_auc"],
            "f1_best": pr_row["f1_best"], "recall_at_p90": pr_row["recall_at_p90"], "recall_at_p95": pr_row["recall_at_p95"],
            "eligible_p90": pr_row["eligible_p90"], "thr_min_cost_p90": pr_row["thr_min_cost_p90"], "total_cost_p90": pr_row["total_cost_p90"],
            "prec_at_p90_cost": pr_row["prec_at_p90_cost"], "rec_str": "—",
            "total_cost_unconstrained": pr_row["total_cost_unconstrained"], "est_export_mb": pr_row["est_export_mb"],
        })
    for r in sorted(all_md_rows, key=lambda x: (0 if x["eligible_p90"] else 1, x["total_cost_p90"])):
        lines.append(
            f"| `{r['name']}` | {r['category']} | {r['roc_auc']:.4f} | {r['pr_auc']:.4f} | {r['f1_best']:.4f} | "
            f"{r['recall_at_p90']:.4f} | {r['recall_at_p95']:.4f} | {'YES' if r['eligible_p90'] else 'NO'} | "
            f"{r['thr_min_cost_p90']:.4f} | €{r['total_cost_p90']:,.2f} | {r['prec_at_p90_cost']:.3f} | {r['rec_str']} | "
            f"€{r['total_cost_unconstrained']:,.2f} | {r['est_export_mb']:.3f} |"
        )

    lines += [
        "",
        "## 3. Selected Winners (Export Budget Check)",
        f"- **(A) Classical**: `{win_a['name']}` (`thr_min_cost={cal_info['A_Classical']['thr_min_cost_p90']:.4f}`, `thr_max_f1={cal_info['A_Classical']['thr_max_f1']:.4f}`, est `{fitted_cache[win_a['name']][3]:.3f} MB`)",
        f"- **(B) Neural**: `{win_b['name']}` (`thr_min_cost={cal_info['B_Neural']['thr_min_cost_p90']:.4f}`, `thr_max_f1={cal_info['B_Neural']['thr_max_f1']:.4f}`, est `{fitted_cache[win_b['name']][3]:.3f} MB`)",
        f"- **(C) Chief (Soft-Vote)**: `{win_c['members']}` (`thr_min_cost={cal_info['C_Chief_Ensemble']['thr_min_cost_p90']:.4f}`, `thr_max_f1={cal_info['C_Chief_Ensemble']['thr_max_f1']:.4f}`, est `{sum(fitted_cache[m['name']][3] for m in chief_members):.3f} MB`)",
        f"- **Total unique exported weights (est)**: **`{summary_json['total_est_export_mb_unique']:.3f} MB`** (target `< {MAX_EXPORT_MB:.1f} MB`)",
        "",
        "## 4. Single Test Evaluation (`X_test`: 42,722 rows, 74 frauds) & Baseline Comparison",
        "| Role | Model | Mode | Thr | ROC-AUC | PR-AUC | Prec | Rec | F1 | TP | FP | FN | Cost (€) | Brier |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in test_eval_rows:
        lines.append(
            f"| {r['role']} | `{r['model']}` | {r['eval_mode']} | {r['threshold']:.4f} | "
            f"{r['roc_auc']:.4f} | {r['pr_auc']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | "
            f"{r['tp']} | {r['fp']} | {r['fn']} | €{r['total_cost_eur']:,.2f} | {r['brier']:.5f} |"
        )

    lines += [
        "",
        "## 5. Isotonic Calibration (Brier Score Before → After)",
        "| Role | Model | OOF Brier Before | OOF Brier After | Test Brier Before | Test Brier After |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for b in brier_summary:
        lines.append(
            f"| {b['role']} | `{b['name']}` | {b['brier_oof_before']:.6f} | {b['brier_oof_after']:.6f} | "
            f"{b['brier_test_before']:.6f} | {b['brier_test_after']:.6f} |"
        )

    lines += [
        "",
        "## 6. 95% Stratified Bootstrap Confidence Intervals (1,000 resamples on Test Set)",
        "| Model | Thr | ROC-AUC [95% CI] | PR-AUC [95% CI] | Precision [95% CI] | Recall [95% CI] | F1 [95% CI] | Cost (€) [95% CI] |",
        "|---|---:|---|---|---|---|---|---|",
    ]
    grouped_ci: dict[tuple[str, float], dict[str, tuple[float, float, float]]] = {}
    for row in ci_rows:
        k = (row["model"], row["threshold"])
        grouped_ci.setdefault(k, {})[row["metric"]] = (row["point"], row["ci95_low"], row["ci95_high"])
    for (mname, thr), md in grouped_ci.items():
        def _f(k, fmt=".3f"):
            pt, lo, hi = md[k]
            return f"{pt:{fmt}} [{lo:{fmt}}, {hi:{fmt}}]"
        lines.append(
            f"| `{mname}` | {thr:.3f} | {_f('roc_auc')} | {_f('pr_auc')} | {_f('precision')} | {_f('recall')} | {_f('f1')} | "
            f"€{md['total_cost_eur'][0]:,.0f} [€{md['total_cost_eur'][1]:,.0f}, €{md['total_cost_eur'][2]:,.0f}] |"
        )

    lines += [
        "",
        "## 7. What Helped, What Did Not, & Honest Limitations",
        "- **What helped**: Proper hyperparameter tuning with early stopping, class-weighting / raw probabilities over aggressive oversampling when enforcing `precision >= 0.90`, and cost-aware threshold selection.",
        "- **Resampling ablation note**: Aggressive oversampling (`SMOTE` / `SMOTE-ENN`) shifts predicted priors upward and increases false positives at default threshold `0.5`, hurting total cost unless recalibrated/threshold-tuned. `SMOTEENN` used `SMOTE(sampling_strategy=0.25)` + `ENN(sampling_strategy='all', n_neighbors=3)` inside each training fold for tractable 15-fold runtime.",
        "- **Honest limits**: The test split contains **only 74 fraud cases**, so each single fraud missed or caught shifts Recall by `1.35%` and high-value fraud transactions dominate EUR total cost (wide bootstrap CIs). Random stratified splitting does not test future temporal drift across days/months.",
        "- **Status**: Stopped after CV candidate table and single test evaluation. No JS export, `metrics.json` edit, or Hub push has been performed yet.",
    ]
    OUT_REPORT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n[improve] Saved -> {OUT_METRICS_CSV}", flush=True)
    print(f"[improve] Saved -> {OUT_CI_CSV}", flush=True)
    print(f"[improve] Saved -> {OUT_REPORT_MD}", flush=True)
    print(f"[improve] Saved -> {OUT_MODEL_DIR / 'improve_summary.json'}", flush=True)
    print(f"[improve] DONE in {time.perf_counter() - t_all:.1f}s (STOPPED BEFORE EXPORT).", flush=True)


if __name__ == "__main__":
    main()
