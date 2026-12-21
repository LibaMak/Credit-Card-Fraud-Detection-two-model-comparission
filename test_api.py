"""Verify the Gradio CCFD API endpoints (/samples and /predict) via gradio_client."""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

from gradio_client import Client


def _validate_prediction(label: str, result: Any) -> None:
    if not isinstance(result, dict):
        raise AssertionError(f"{label}: expected dict, got {type(result).__name__}: {result}")
    for key in ("model_a", "model_b"):
        if key not in result:
            raise AssertionError(f"{label}: missing '{key}' in response: {result}")
        sub = result[key]
        for field in ("fraud_probability", "label", "inference_ms"):
            if field not in sub:
                raise AssertionError(f"{label}: missing '{field}' in {key}: {sub}")
        prob = sub["fraud_probability"]
        if not (isinstance(prob, (int, float)) and 0.0 <= float(prob) <= 1.0):
            raise AssertionError(f"{label}: invalid fraud_probability in {key}: {prob}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Test CCFD Gradio API endpoints")
    parser.add_argument(
        "base_url",
        nargs="?",
        default="http://127.0.0.1:7860",
        help="Gradio Space or local server base URL (default: http://127.0.0.1:7860)",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[test_api] Connecting to {args.base_url} ...", flush=True)
    client = Client(args.base_url)

    # 1) Test /samples
    t_s = time.perf_counter()
    samples = client.predict(api_name="/samples")
    dt_s = time.perf_counter() - t_s
    if not isinstance(samples, dict):
        raise AssertionError(f"/samples did not return a dict: {type(samples)}")
    fraud_rows = samples.get("fraud", [])
    normal_rows = samples.get("normal", [])
    assert len(fraud_rows) == 20, f"Expected 20 fraud samples, got {len(fraud_rows)}"
    assert len(normal_rows) == 20, f"Expected 20 normal samples, got {len(normal_rows)}"
    print(
        f"[test_api] /samples OK ({len(fraud_rows)} fraud, {len(normal_rows)} normal) "
        f"in {dt_s:.2f}s",
        flush=True,
    )

    # 2) Test /predict on 1 fraud sample
    fraud_sample = fraud_rows[0]
    t_f = time.perf_counter()
    res_fraud = client.predict(
        json.dumps(fraud_sample["features"]), api_name="/predict"
    )
    dt_f = time.perf_counter() - t_f
    _validate_prediction("fraud_sample", res_fraud)
    print(
        f"\n[test_api] /predict on {fraud_sample['id']} "
        f"(true_label=1, amount={fraud_sample['amount']}) [{dt_f:.2f}s]:"
    )
    print(json.dumps(res_fraud, indent=2))

    # 3) Test /predict on 1 normal sample
    normal_sample = normal_rows[0]
    t_n = time.perf_counter()
    res_normal = client.predict(
        json.dumps(normal_sample["features"]), api_name="/predict"
    )
    dt_n = time.perf_counter() - t_n
    _validate_prediction("normal_sample", res_normal)
    print(
        f"\n[test_api] /predict on {normal_sample['id']} "
        f"(true_label=0, amount={normal_sample['amount']}) [{dt_n:.2f}s]:"
    )
    print(json.dumps(res_normal, indent=2))

    print(
        f"\n[test_api] ALL CHECKS PASSED in {time.perf_counter() - t0:.2f}s.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
