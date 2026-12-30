"""Generate frontend/hard_cases.json from the TEST split where any deployed model is wrong.

Collects up to 20 missed frauds and up to 20 false alarms at each model's tuned OOF threshold.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data import SCALER_PATH, prepare_or_load_splits  # noqa: E402
from models import load_rnn_state, predict_proba_rnn  # noqa: E402

IMP_DIR = PROJECT_ROOT / "models" / "improved"
OUT_JSON = PROJECT_ROOT / "frontend" / "hard_cases.json"
MAX_PER_CLASS = 20


def main() -> None:
    splits = prepare_or_load_splits(force_rebuild=False)
    X_test, y_test = splits["X_test"], splits["y_test"]
    scaler = joblib.load(SCALER_PATH)
    summary = json.loads((IMP_DIR / "improve_summary.json").read_text(encoding="utf-8"))

    thr_a = float(summary["winners"]["A_Classical"]["thresholds"]["thr_min_cost_p90"])
    thr_b = float(summary["winners"]["B_Neural"]["thresholds"]["thr_min_cost_p90"])
    thr_c = float(summary["winners"]["C_Chief_Ensemble"]["thresholds"]["thr_min_cost_p90"])

    # Score full test set on CPU for deterministic consistency
    xgb_a = joblib.load(IMP_DIR / "model_a.joblib")
    xgb_a.set_params(device="cpu")
    mlp_b = joblib.load(IMP_DIR / "model_b.joblib")

    rnn_prefix = IMP_DIR / "chief_members" / "m3_Neural_LSTM_GRU_Weighted"
    cpu = torch.device("cpu")
    lstm_c = load_rnn_state("lstm", rnn_prefix.with_name(rnn_prefix.name + "_lstm.pt"), device=cpu)
    gru_c = load_rnn_state("gru", rnn_prefix.with_name(rnn_prefix.name + "_gru.pt"), device=cpu)
    meta_c = joblib.load(rnn_prefix.with_name(rnn_prefix.name + "_meta.joblib"))

    print("[hard_cases] Scoring 42,722 test rows with A, B, and C ...", flush=True)
    p_a = xgb_a.predict_proba(X_test)[:, 1]
    p_b = mlp_b.predict_proba(X_test)[:, 1]
    pl = predict_proba_rnn(lstm_c, X_test, device=cpu)
    pg = predict_proba_rnn(gru_c, X_test, device=cpu)
    p_rnn = meta_c.predict_proba(np.column_stack([pl, pg]))[:, 1]
    p_c = (p_a + p_b + p_rnn) / 3.0

    pred_a = (p_a >= thr_a).astype(int)
    pred_b = (p_b >= thr_b).astype(int)
    pred_c = (p_c >= thr_c).astype(int)

    raw_ta = scaler.inverse_transform(X_test[:, [0, 29]].astype(np.float64))
    time_raw = np.maximum(raw_ta[:, 0], 0.0)
    amt_raw = np.maximum(raw_ta[:, 1], 0.0)

    missed_candidates = []
    fp_candidates = []

    for i in range(len(y_test)):
        wrong = []
        if pred_a[i] != y_test[i]:
            wrong.append("A")
        if pred_b[i] != y_test[i]:
            wrong.append("B")
        if pred_c[i] != y_test[i]:
            wrong.append("C")
        if not wrong:
            continue
        if y_test[i] == 1:
            missed_candidates.append((i, wrong, float(amt_raw[i]), len(wrong)))
        else:
            fp_candidates.append((i, wrong, float(max(p_a[i], p_b[i], p_c[i])), len(wrong)))

    # Prioritize highest-impact missed frauds (most models wrong, then highest EUR amount)
    missed_candidates.sort(key=lambda t: (-t[3], -t[2]))
    # Prioritize hardest false alarms (most models wrong, then highest score)
    fp_candidates.sort(key=lambda t: (-t[3], -t[2]))

    def _pack(items, hard_type: str, true_label: int):
        out = []
        for idx, wrong, _, _ in items[:MAX_PER_CLASS]:
            row = X_test[idx].astype(np.float64).copy()
            row[0] = float(raw_ta[idx, 0])
            row[29] = float(raw_ta[idx, 1])
            out.append(
                {
                    "id": f"hard_{hard_type}_{idx}",
                    "test_idx": int(idx),
                    "true_label": int(true_label),
                    "hard_type": hard_type,
                    "wrong_models": wrong,
                    "time": round(float(time_raw[idx]), 2),
                    "amount": round(float(amt_raw[idx]), 2),
                    "py_probs": {
                        "a": round(float(p_a[idx]), 6),
                        "b": round(float(p_b[idx]), 6),
                        "c": round(float(p_c[idx]), 6),
                    },
                    "features": [round(float(v), 6) for v in row],
                }
            )
        return out

    missed_list = _pack(missed_candidates, "missed_fraud", 1)
    fp_list = _pack(fp_candidates, "false_alarm", 0)

    payload = {
        "note": "Demo samples are not representative; see the metrics table for test-set performance.",
        "thresholds": {
            "model_a": round(thr_a, 4),
            "model_b": round(thr_b, 4),
            "model_c": round(thr_c, 4),
        },
        "total_found": {
            "missed_frauds_total": len(missed_candidates),
            "false_alarms_total": len(fp_candidates),
        },
        "missed_frauds": missed_list,
        "false_alarms": fp_list,
        "cases": missed_list + fp_list,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[hard_cases] Wrote {OUT_JSON}: {len(missed_list)} missed frauds (of {len(missed_candidates)}), "
        f"{len(fp_list)} false alarms (of {len(fp_candidates)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
