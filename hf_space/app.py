"""Gradio inference app comparing Paper A and Paper B credit card fraud models.

Loads both models from public Hugging Face Hub repositories on CPU (map_location="cpu")
and exposes two API endpoints:
- api_name="predict": JSON string of 30 raw values [Time, V1..V28, Amount] -> predictions JSON
- api_name="samples": 20 fraud + 20 normal raw rows from the untouched TEST split
"""

from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Any

import gradio as gr
import joblib
import numpy as np
import torch
from huggingface_hub import hf_hub_download

REPO_A = "LibaMaknojia/ccfd-paper-a"
REPO_B = "LibaMaknojia/ccfd-paper-b"
SCALE_INDICES = [0, 29]  # Time, Amount
THRESHOLD = 0.5
SAMPLES_PATH = Path(__file__).resolve().parent / "sample_transactions.json"


def _load_models_module(path: str) -> Any:
    spec = importlib.util.spec_from_file_location("paper_b_models", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import models.py from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _init_artifacts() -> dict[str, Any]:
    t0 = time.perf_counter()
    print("[space] Downloading model artifacts from Hugging Face Hub ...", flush=True)
    device = torch.device("cpu")

    # Paper A
    model_a_path = hf_hub_download(repo_id=REPO_A, filename="model.joblib")
    scaler_path = hf_hub_download(repo_id=REPO_A, filename="scaler.joblib")
    model_a = joblib.load(model_a_path)
    scaler = joblib.load(scaler_path)

    # Paper B
    lstm_path = hf_hub_download(repo_id=REPO_B, filename="lstm.pt")
    gru_path = hf_hub_download(repo_id=REPO_B, filename="gru.pt")
    meta_path = hf_hub_download(repo_id=REPO_B, filename="meta_mlp.joblib")
    models_py_path = hf_hub_download(repo_id=REPO_B, filename="models.py")

    models_mod = _load_models_module(models_py_path)
    lstm = models_mod.FraudLSTM(input_size=1, hidden_size=64, num_layers=1).to(device)
    gru = models_mod.FraudGRU(input_size=1, hidden_size=64, num_layers=1).to(device)

    lstm.load_state_dict(torch.load(lstm_path, map_location=device, weights_only=True))
    gru.load_state_dict(torch.load(gru_path, map_location=device, weights_only=True))
    lstm.eval()
    gru.eval()

    meta_mlp = joblib.load(meta_path)

    if not SAMPLES_PATH.exists():
        raise FileNotFoundError(f"Missing sample transactions file: {SAMPLES_PATH}")
    samples_data = json.loads(SAMPLES_PATH.read_text(encoding="utf-8"))

    print(
        f"[space] Loaded Paper A ({REPO_A}), Paper B ({REPO_B}), and "
        f"{len(samples_data.get('fraud', []))}+{len(samples_data.get('normal', []))} "
        f"test samples on CPU in {time.perf_counter() - t0:.2f}s.",
        flush=True,
    )
    return {
        "model_a": model_a,
        "scaler": scaler,
        "lstm": lstm,
        "gru": gru,
        "meta_mlp": meta_mlp,
        "samples": samples_data,
        "device": device,
    }


ARTIFACTS = _init_artifacts()


def _parse_request(features_json: str) -> tuple[np.ndarray, float]:
    """Parse either a raw JSON array of 30 floats or {"features": [...], "threshold": t}."""
    try:
        parsed = json.loads(features_json)
    except Exception as exc:
        raise gr.Error(f"Invalid JSON input: {exc}") from exc

    threshold = THRESHOLD
    if isinstance(parsed, dict) and "features" in parsed:
        values = parsed["features"]
        if "threshold" in parsed and parsed["threshold"] is not None:
            try:
                threshold = float(parsed["threshold"])
            except (TypeError, ValueError) as exc:
                raise gr.Error(f"Invalid threshold value: {parsed['threshold']}") from exc
            if not np.isfinite(threshold) or not (0.01 <= threshold <= 0.99):
                raise gr.Error(
                    f"Threshold must be between 0.01 and 0.99, got {threshold}."
                )
    elif isinstance(parsed, list):
        values = parsed
    else:
        raise gr.Error(
            'Input must be a JSON array of 30 numbers or {"features": [...30 numbers...], "threshold": 0.5}.'
        )

    if not isinstance(values, list) or len(values) != 30:
        got = len(values) if isinstance(values, list) else type(values).__name__
        raise gr.Error(
            f"Expected exactly 30 features [Time, V1..V28, Amount], got {got}."
        )

    try:
        arr = np.asarray(values, dtype=np.float32).reshape(1, 30)
    except (TypeError, ValueError) as exc:
        raise gr.Error(f"All 30 features must be numeric: {exc}") from exc

    if not np.all(np.isfinite(arr)):
        raise gr.Error("All 30 features must be finite numbers (no NaN/Inf).")
    return arr, threshold


def predict(features_json: str) -> dict[str, Any]:
    """Run Paper A and Paper B on a single raw transaction [Time, V1..V28, Amount]."""
    x_raw, threshold = _parse_request(features_json)
    x_scaled = x_raw.copy()
    x_scaled[:, SCALE_INDICES] = ARTIFACTS["scaler"].transform(
        x_scaled[:, SCALE_INDICES]
    ).astype(np.float32)

    # Model A — Paper A (RandomForest + SMOTE)
    t_a = time.perf_counter()
    prob_a = float(ARTIFACTS["model_a"].predict_proba(x_scaled)[0, 1])
    ms_a = (time.perf_counter() - t_a) * 1000.0

    # Model B — Paper B (LSTM + GRU + MLP stacking ensemble, CPU)
    t_b = time.perf_counter()
    x_seq = torch.from_numpy(x_scaled).unsqueeze(-1).to(ARTIFACTS["device"])
    with torch.no_grad():
        p_lstm = float(ARTIFACTS["lstm"](x_seq).item())
        p_gru = float(ARTIFACTS["gru"](x_seq).item())
    stack_in = np.array([[p_lstm, p_gru]], dtype=np.float32)
    prob_b = float(ARTIFACTS["meta_mlp"].predict_proba(stack_in)[0, 1])
    ms_b = (time.perf_counter() - t_b) * 1000.0

    return {
        "threshold": round(threshold, 4),
        "model_a": {
            "name": "Paper A — RandomForest (SMOTE)",
            "fraud_probability": round(prob_a, 6),
            "label": "Fraud" if prob_a >= threshold else "Normal",
            "prediction": int(prob_a >= threshold),
            "inference_ms": round(ms_a, 4),
        },
        "model_b": {
            "name": "Paper B — LSTM+GRU Stacking (SMOTE-ENN)",
            "fraud_probability": round(prob_b, 6),
            "label": "Fraud" if prob_b >= threshold else "Normal",
            "prediction": int(prob_b >= threshold),
            "inference_ms": round(ms_b, 4),
            "base_probabilities": {
                "lstm": round(p_lstm, 6),
                "gru": round(p_gru, 6),
            },
        },
    }


def get_samples() -> dict[str, Any]:
    """Return 20 fraud and 20 normal raw transactions from the test split."""
    return ARTIFACTS["samples"]


DEFAULT_EXAMPLE = json.dumps(ARTIFACTS["samples"]["fraud"][0]["features"])

with gr.Blocks(title="CCFD — Paper A vs Paper B") as demo:
    gr.Markdown(
        "# Credit Card Fraud Detection: Paper A vs Paper B\n"
        "Compare **Paper A** (`RandomForest + SMOTE`, Jemai et al., *IEEE Access* 2024) and "
        "**Paper B** (`LSTM + GRU + MLP Stacking + SMOTE-ENN`, Mienye & Sun, *IEEE Access* 2023) "
        "on raw transaction vectors `[Time, V1..V28, Amount]` (scaled server-side on `Time` and `Amount`)."
    )

    with gr.Row():
        with gr.Column(scale=1):
            features_in = gr.Textbox(
                label="Transaction JSON (30 raw values: [Time, V1..V28, Amount])",
                value=DEFAULT_EXAMPLE,
                lines=5,
            )
            with gr.Row():
                predict_btn = gr.Button("Analyze Transaction", variant="primary")
                samples_btn = gr.Button("Load Test Samples (20 fraud + 20 normal)")
        with gr.Column(scale=1):
            pred_out = gr.JSON(label="Prediction Output (/predict)")

    samples_out = gr.JSON(label="Test Set Samples (/samples)")

    predict_btn.click(
        fn=predict,
        inputs=[features_in],
        outputs=[pred_out],
        api_name="predict",
    )
    samples_btn.click(
        fn=get_samples,
        inputs=[],
        outputs=[samples_out],
        api_name="samples",
    )


if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
    )
