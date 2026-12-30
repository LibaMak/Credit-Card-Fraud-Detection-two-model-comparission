"""Export untouched baseline models + Part 1 improved models (A, B, C) to JS ES modules.

Outputs:
- api/weights.js                        (mirrored to frontend/weights.js)
- models/improved/_parity_ref_120.json  (120 test rows: 60 fraud + 60 normal w/ Python probs)
- results/metrics.json                  (updated with `improved` block; baselines untouched)
- frontend/metrics.json                 (mirror of results/metrics.json)

Does NOT push to Hugging Face Hub or deploy any Space.
"""

from __future__ import annotations

import base64
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data import SCALER_PATH, prepare_or_load_splits  # noqa: E402
from models import load_rnn_state, predict_proba_rnn  # noqa: E402

IMP_DIR = PROJECT_ROOT / "models" / "improved"
SUMMARY_JSON = IMP_DIR / "improve_summary.json"
CI_CSV = PROJECT_ROOT / "results" / "improved_ci.csv"
METRICS_JSON = PROJECT_ROOT / "results" / "metrics.json"
FRONTEND_METRICS_JSON = PROJECT_ROOT / "frontend" / "metrics.json"
OUT_WEIGHTS_API = PROJECT_ROOT / "api" / "weights.js"
OUT_WEIGHTS_FE = PROJECT_ROOT / "frontend" / "weights.js"
OUT_PARITY_REF = IMP_DIR / "_parity_ref_120.json"


def tensor_to_b64_f32(t: torch.Tensor) -> str:
    arr = np.ascontiguousarray(t.detach().cpu().numpy(), dtype="<f4")
    return base64.b64encode(arr.tobytes()).decode("ascii")


def np_to_b64_f32(arr: np.ndarray) -> str:
    c = np.ascontiguousarray(arr, dtype="<f4")
    return base64.b64encode(c.tobytes()).decode("ascii")


def export_rf_trees(rf: Any) -> list[dict[str, Any]]:
    trees: list[dict[str, Any]] = []
    for est in rf.estimators_:
        tr = est.tree_
        vals = tr.value.squeeze(1)
        totals = vals.sum(axis=1)
        probs = np.where(totals > 0, vals[:, 1] / np.maximum(totals, 1e-12), 0.0)
        trees.append(
            {
                "children_left": [int(x) for x in tr.children_left],
                "children_right": [int(x) for x in tr.children_right],
                "feature": [int(x) for x in tr.feature],
                "threshold": [float(x) for x in tr.threshold],
                "prob_pos": [float(x) for x in probs],
            }
        )
    return trees


def export_xgb_model(clf: Any, feature_names: list[str]) -> dict[str, Any]:
    import os
    import tempfile

    booster = clf.get_booster()
    fd, tmp_path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        booster.save_model(tmp_path)
        raw_model = json.loads(Path(tmp_path).read_text(encoding="utf-8"))
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    bs_raw = raw_model["learner"]["learner_model_param"]["base_score"]
    if isinstance(bs_raw, str):
        bs_clean = bs_raw.strip().strip("[]").split(",")[0].strip()
        base_prob = float(bs_clean)
    else:
        base_prob = float(bs_raw)
    base_prob = min(max(base_prob, 1e-12), 1.0 - 1e-12)
    base_margin = float(math.log(base_prob / (1.0 - base_prob)))

    raw_trees = raw_model["learner"]["gradient_booster"]["model"]["trees"]
    best_it = getattr(clf, "best_iteration", None)
    if best_it is not None:
        raw_trees = raw_trees[: int(best_it) + 1]

    trees: list[dict[str, Any]] = []
    for rt in raw_trees:
        left = [int(x) for x in rt["left_children"]]
        right = [int(x) for x in rt["right_children"]]
        sidx = [int(x) for x in rt["split_indices"]]
        scond = [float(x) for x in rt["split_conditions"]]
        # For leaf nodes (left[i] == -1), store feat = -1 and leaf = scond[i]
        feat = [-1 if left[i] == -1 else sidx[i] for i in range(len(left))]
        thr = [0.0 if left[i] == -1 else scond[i] for i in range(len(left))]
        leaf = [scond[i] if left[i] == -1 else 0.0 for i in range(len(left))]
        trees.append({"feat": feat, "thr": thr, "left": left, "right": right, "leaf": leaf})

    return {
        "name": "XGBoost Tuned (Model A)",
        "base_score_prob": base_prob,
        "base_margin": base_margin,
        "n_trees": len(trees),
        "trees": trees,
    }


def export_mlp_model(mlp: Any, name: str) -> dict[str, Any]:
    return {
        "name": name,
        "activation": str(mlp.activation),
        "out_activation": str(mlp.out_activation_),
        "shapes": [[int(c.shape[0]), int(c.shape[1])] for c in mlp.coefs_],
        "coefs": [np_to_b64_f32(c) for c in mlp.coefs_],
        "intercepts": [np_to_b64_f32(b) for b in mlp.intercepts_],
    }


def export_rnn_dict(sd: dict[str, torch.Tensor]) -> dict[str, Any]:
    return {
        "hidden_size": int(sd["fc.weight"].shape[1]),
        "weight_ih_l0": tensor_to_b64_f32(sd["rnn.weight_ih_l0"]),
        "weight_hh_l0": tensor_to_b64_f32(sd["rnn.weight_hh_l0"]),
        "bias_ih_l0": tensor_to_b64_f32(sd["rnn.bias_ih_l0"]),
        "bias_hh_l0": tensor_to_b64_f32(sd["rnn.bias_hh_l0"]),
        "fc_weight": tensor_to_b64_f32(sd["fc.weight"]),
        "fc_bias": tensor_to_b64_f32(sd["fc.bias"]),
    }


def main() -> None:
    import pandas as pd

    print("[export_improved] Loading splits, scaler, baselines & improved models ...", flush=True)
    splits = prepare_or_load_splits(force_rebuild=False)
    feature_names = splits["feature_names"]
    X_train, X_val = splits["X_train"], splits["X_val"]
    X_test, y_test = splits["X_test"], splits["y_test"]
    X_dev = np.vstack([X_train, X_val]).astype(np.float32)

    scaler = joblib.load(SCALER_PATH)
    summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))

    # Untouched baselines
    rf_base = joblib.load(PROJECT_ROOT / "models" / "paper_a" / "paper_a_rf_smote.joblib")
    meta_base = joblib.load(PROJECT_ROOT / "models" / "paper_b" / "meta_smoteenn.joblib")
    lstm_base_sd = torch.load(PROJECT_ROOT / "models" / "paper_b" / "lstm_smoteenn.pt", map_location="cpu", weights_only=True)
    gru_base_sd = torch.load(PROJECT_ROOT / "models" / "paper_b" / "gru_smoteenn.pt", map_location="cpu", weights_only=True)

    # Improved winners (A: XGB, B: MLP, C member 3: LSTM+GRU Weighted w/ LogisticRegression meta)
    xgb_a = joblib.load(IMP_DIR / "model_a.joblib")
    mlp_b = joblib.load(IMP_DIR / "model_b.joblib")
    rnn_prefix = IMP_DIR / "chief_members" / "m3_Neural_LSTM_GRU_Weighted"
    lstm_c_sd = torch.load(rnn_prefix.with_name(rnn_prefix.name + "_lstm.pt"), map_location="cpu", weights_only=True)
    gru_c_sd = torch.load(rnn_prefix.with_name(rnn_prefix.name + "_gru.pt"), map_location="cpu", weights_only=True)
    meta_c = joblib.load(rnn_prefix.with_name(rnn_prefix.name + "_meta.joblib"))

    thr_a = float(summary["winners"]["A_Classical"]["thresholds"]["thr_min_cost_p90"])
    thr_b = float(summary["winners"]["B_Neural"]["thresholds"]["thr_min_cost_p90"])
    thr_c = float(summary["winners"]["C_Chief_Ensemble"]["thresholds"]["thr_min_cost_p90"])

    # Training (dev) feature z-score stats on scaled space (for Part 4.4 hologram)
    dev_mean = np.mean(X_dev, axis=0).astype(np.float64)
    dev_std = np.maximum(np.std(X_dev, axis=0).astype(np.float64), 1e-6)

    weights = {
        "version": "2.0-improved",
        "scaler": {
            "indices": [0, 29],
            "mean": [float(x) for x in scaler.mean_],
            "scale": [float(x) for x in scaler.scale_],
        },
        "feature_stats": {
            "names": feature_names,
            "mean": [round(float(x), 7) for x in dev_mean],
            "std": [round(float(x), 7) for x in dev_std],
        },
        "default_thresholds": {
            "model_a": round(thr_a, 6),
            "model_b": round(thr_b, 6),
            "model_c": round(thr_c, 6),
        },
        # Untouched baselines (kept for comparison/legacy calls)
        "paper_a_rf": {
            "name": "Paper A — RandomForest (SMOTE)",
            "trees": export_rf_trees(rf_base),
        },
        "paper_b_lstm": export_rnn_dict(lstm_base_sd),
        "paper_b_gru": export_rnn_dict(gru_base_sd),
        "paper_b_meta": {
            "name": "Paper B — LSTM+GRU Stacking (SMOTE-ENN)",
            "activation": str(meta_base.activation),
            "out_activation": str(meta_base.out_activation_),
            "coefs": [c.astype(float).tolist() for c in meta_base.coefs_],
            "intercepts": [b.astype(float).tolist() for b in meta_base.intercepts_],
        },
        # Improved models (A, B, and C's 3rd member)
        "improved_a_xgb": export_xgb_model(xgb_a, feature_names),
        "improved_b_mlp": export_mlp_model(mlp_b, "MLP Neural (Model B)"),
        "improved_c_rnn": {
            "name": "LSTM+GRU Weighted (Chief Member 3)",
            "lstm": export_rnn_dict(lstm_c_sd),
            "gru": export_rnn_dict(gru_c_sd),
            "meta_lr": {
                "coef": [float(x) for x in meta_c.coef_.ravel()],
                "intercept": float(meta_c.intercept_.ravel()[0]),
            },
        },
        "chief_meta": {
            "name": "Chief Soft-Vote Ensemble (Model C)",
            "members": ["XGB_Tuned_Top1", "MLP_Raw", "Neural_LSTM_GRU_Weighted"],
        },
    }

    payload = (
        "// Auto-generated by src/export_improved.py — baseline + Part 1 improved weights.\n"
        f"export const WEIGHTS = {json.dumps(weights, separators=(',', ':'))};\n"
    )
    OUT_WEIGHTS_API.write_text(payload, encoding="utf-8")
    shutil.copy2(OUT_WEIGHTS_API, OUT_WEIGHTS_FE)

    sz_mb = OUT_WEIGHTS_API.stat().st_size / (1024 * 1024)
    print(f"[export_improved] Wrote {OUT_WEIGHTS_API} ({sz_mb:.3f} MB)", flush=True)
    print(f"[export_improved] Mirrored -> {OUT_WEIGHTS_FE} ({sz_mb:.3f} MB)", flush=True)
    assert sz_mb < 5.0, f"weights.js exceeded 5 MB limit: {sz_mb:.3f} MB"

    # Build 120-row parity reference (60 fraud + 60 normal from X_test)
    rng = np.random.default_rng(42)
    pos_idx = rng.choice(np.where(y_test == 1)[0], size=60, replace=False)
    neg_idx = rng.choice(np.where(y_test == 0)[0], size=60, replace=False)
    sel_idx = np.concatenate([pos_idx, neg_idx])

    Xs = X_test[sel_idx]
    ys = y_test[sel_idx]

    # Inverse-transform Time & Amount to raw units so JS applies scaler once
    raw_ta = scaler.inverse_transform(Xs[:, [0, 29]].astype(np.float64))
    X_raw = Xs.astype(np.float64).copy()
    X_raw[:, 0] = raw_ta[:, 0]
    X_raw[:, 29] = raw_ta[:, 1]

    # Python reference predictions on CPU for exact float32 parity
    cpu = torch.device("cpu")
    xgb_a.set_params(device="cpu")
    p_a = xgb_a.predict_proba(Xs)[:, 1]
    p_b = mlp_b.predict_proba(Xs)[:, 1]

    lstm_c_m = load_rnn_state("lstm", rnn_prefix.with_name(rnn_prefix.name + "_lstm.pt"), device=cpu)
    gru_c_m = load_rnn_state("gru", rnn_prefix.with_name(rnn_prefix.name + "_gru.pt"), device=cpu)
    pl_c = predict_proba_rnn(lstm_c_m, Xs, device=cpu)
    pg_c = predict_proba_rnn(gru_c_m, Xs, device=cpu)
    p_rnn = meta_c.predict_proba(np.column_stack([pl_c, pg_c]))[:, 1]
    p_c = (p_a + p_b + p_rnn) / 3.0

    # Baseline reference probabilities
    pb_a = rf_base.predict_proba(Xs)[:, 1]
    lstm_bm = load_rnn_state("lstm", PROJECT_ROOT / "models" / "paper_b" / "lstm_smoteenn.pt", device=cpu)
    gru_bm = load_rnn_state("gru", PROJECT_ROOT / "models" / "paper_b" / "gru_smoteenn.pt", device=cpu)
    pl_b = predict_proba_rnn(lstm_bm, Xs, device=cpu)
    pg_b = predict_proba_rnn(gru_bm, Xs, device=cpu)
    pb_b = meta_base.predict_proba(np.column_stack([pl_b, pg_b]))[:, 1]

    ref_rows = []
    for i in range(len(sel_idx)):
        ref_rows.append(
            {
                "test_idx": int(sel_idx[i]),
                "true_label": int(ys[i]),
                "features": [float(v) for v in X_raw[i]],
                "p_a": float(p_a[i]),
                "p_b": float(p_b[i]),
                "p_rnn": float(p_rnn[i]),
                "p_rnn_lstm": float(pl_c[i]),
                "p_rnn_gru": float(pg_c[i]),
                "p_c": float(p_c[i]),
                "base_a": float(pb_a[i]),
                "base_b": float(pb_b[i]),
            }
        )

    OUT_PARITY_REF.write_text(
        json.dumps(
            {
                "n_rows": len(ref_rows),
                "thresholds": {"model_a": thr_a, "model_b": thr_b, "model_c": thr_c},
                "rows": ref_rows,
            }
        ),
        encoding="utf-8",
    )
    print(f"[export_improved] Wrote {OUT_PARITY_REF} ({len(ref_rows)} test rows)", flush=True)

    # Update results/metrics.json (keeping ALL existing baseline keys untouched!)
    metrics_doc = json.loads(METRICS_JSON.read_text(encoding="utf-8"))
    ci_df = pd.read_csv(CI_CSV)

    def _ci_for(model_prefix: str) -> dict[str, Any]:
        sub = ci_df[ci_df["model"].str.startswith(model_prefix)]
        out = {}
        for _, r in sub.iterrows():
            out[str(r["metric"])] = {
                "point": float(r["point"]),
                "low": float(r["ci95_low"]),
                "high": float(r["ci95_high"]),
            }
        return out

    def _pick_eval(role: str, mode: str) -> dict[str, Any]:
        for r in summary["test_eval_rows"]:
            if r["role"] == role and r["eval_mode"] == mode:
                return r
        raise KeyError(f"Missing eval row for {role} / {mode}")

    brier_map = {b["role"]: b for b in summary["brier_summary"]}
    metrics_doc["improved"] = {
        "note": "Part 1 improved Paper A & Paper B models trained on train+val; test set touched once. Baselines remain untouched above.",
        "default_thresholds": {
            "model_a": round(thr_a, 4),
            "model_b": round(thr_b, 4),
            "model_c": round(thr_c, 4),
        },
        "total_weights_mb": round(sz_mb, 3),
        "n_features": int(summary["n_features"]),
        "use_extra_features": bool(summary["use_extra_features"]),
        "models": [
            {
                "id": "Improved_A_XGB_Tuned_Top1",
                "role": "model_a",
                "display_name": "Officer Arthur · XGBoost Tuned (Model A)",
                "paper_family": "Paper A (Jemai et al., 2024)",
                "at_0_5": _pick_eval("A_Classical", "default_0.5_raw"),
                "at_tuned": _pick_eval("A_Classical", "tuned_min_cost_raw"),
                "at_max_f1": _pick_eval("A_Classical", "tuned_max_f1_raw"),
                "brier": brier_map["A_Classical"],
                "bootstrap_ci_95": _ci_for("A_Classical"),
            },
            {
                "id": "Improved_B_MLP_Raw",
                "role": "model_b",
                "display_name": "Analyst Sofia · MLP Neural (Model B)",
                "paper_family": "Paper B (Mienye & Sun, 2023)",
                "at_0_5": _pick_eval("B_Neural", "default_0.5_raw"),
                "at_tuned": _pick_eval("B_Neural", "tuned_min_cost_raw"),
                "at_max_f1": _pick_eval("B_Neural", "tuned_max_f1_raw"),
                "brier": brier_map["B_Neural"],
                "bootstrap_ci_95": _ci_for("B_Neural"),
            },
            {
                "id": "Improved_C_Chief_SoftVote",
                "role": "model_c",
                "display_name": "Director Claire · Chief Soft-Vote (Model C)",
                "paper_family": "Paper A + B Ensemble (XGB + MLP + LSTM+GRU)",
                "members": ["XGB_Tuned_Top1", "MLP_Raw", "Neural_LSTM_GRU_Weighted"],
                "at_0_5": _pick_eval("C_Chief_Ensemble", "default_0.5_raw"),
                "at_tuned": _pick_eval("C_Chief_Ensemble", "tuned_min_cost_raw"),
                "at_max_f1": _pick_eval("C_Chief_Ensemble", "tuned_max_f1_raw"),
                "brier": brier_map["C_Chief_Ensemble"],
                "bootstrap_ci_95": _ci_for("C_Chief_Ensemble"),
            },
        ],
    }

    METRICS_JSON.write_text(json.dumps(metrics_doc, indent=2), encoding="utf-8")
    shutil.copy2(METRICS_JSON, FRONTEND_METRICS_JSON)
    print(f"[export_improved] Updated {METRICS_JSON} and {FRONTEND_METRICS_JSON}", flush=True)
    print("[export_improved] DONE.", flush=True)


if __name__ == "__main__":
    main()
