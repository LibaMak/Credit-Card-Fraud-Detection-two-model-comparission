"""Data loading, stratified 70/15/15 splitting, and leak-free scaling."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_CSV = PROJECT_ROOT / "data" / "creditcard.csv"
SPLITS_PATH = PROJECT_ROOT / "data" / "splits.npz"
SCALER_PATH = PROJECT_ROOT / "models" / "scaler.joblib"

RANDOM_STATE = 42
SCALE_COLS = ["Time", "Amount"]


def _print_split_stats(name: str, X: np.ndarray, y: np.ndarray) -> None:
    fraud = int(np.sum(y == 1))
    total = len(y)
    pct = (fraud / total) * 100.0 if total else 0.0
    print(
        f"  {name:<5}: X={X.shape}, y={y.shape}, fraud={fraud:,} ({pct:.4f}%)",
        flush=True,
    )


def prepare_or_load_splits(force_rebuild: bool = False) -> dict[str, Any]:
    """Load cached splits/scaler if available, otherwise build from CSV."""
    t0 = time.perf_counter()

    if not DATA_CSV.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_CSV}. Place creditcard.csv in data/."
        )

    if SPLITS_PATH.exists() and SCALER_PATH.exists() and not force_rebuild:
        print(f"[data] Loading cached splits from {SPLITS_PATH} ...", flush=True)
        raw = np.load(SPLITS_PATH, allow_pickle=True)
        data = {
            "X_train": raw["X_train"].astype(np.float32),
            "y_train": raw["y_train"].astype(np.int64),
            "X_val": raw["X_val"].astype(np.float32),
            "y_val": raw["y_val"].astype(np.int64),
            "X_test": raw["X_test"].astype(np.float32),
            "y_test": raw["y_test"].astype(np.int64),
            "feature_names": [str(c) for c in raw["feature_names"].tolist()],
        }
        _print_split_stats("train", data["X_train"], data["y_train"])
        _print_split_stats("val", data["X_val"], data["y_val"])
        _print_split_stats("test", data["X_test"], data["y_test"])
        print(f"[data] Loaded in {time.perf_counter() - t0:.2f}s.", flush=True)
        return data

    print(f"[data] Reading {DATA_CSV} ...", flush=True)
    df = pd.read_csv(DATA_CSV)
    print(
        f"[data] Raw CSV shape: {df.shape}, nulls: {int(df.isna().sum().sum())}, "
        f"class counts: {df['Class'].value_counts().sort_index().to_dict()}",
        flush=True,
    )

    feature_names = [c for c in df.columns if c != "Class"]
    X = df[feature_names].to_numpy(dtype=np.float32)
    y = df["Class"].to_numpy(dtype=np.int64)

    # Stratified 70% train / 15% val / 15% test
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )

    # Fit StandardScaler on Time and Amount using TRAINING split only.
    scale_indices = [feature_names.index(col) for col in SCALE_COLS]
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_val = X_val.copy()
    X_test = X_test.copy()

    X_train[:, scale_indices] = scaler.fit_transform(
        X_train[:, scale_indices]
    ).astype(np.float32)
    X_val[:, scale_indices] = scaler.transform(X_val[:, scale_indices]).astype(
        np.float32
    )
    X_test[:, scale_indices] = scaler.transform(X_test[:, scale_indices]).astype(
        np.float32
    )

    SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLITS_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(scaler, SCALER_PATH)
    np.savez_compressed(
        SPLITS_PATH,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        feature_names=np.array(feature_names, dtype=object),
    )

    print(f"[data] Saved scaler -> {SCALER_PATH}", flush=True)
    print(f"[data] Saved splits -> {SPLITS_PATH}", flush=True)
    _print_split_stats("train", X_train, y_train)
    _print_split_stats("val", X_val, y_val)
    _print_split_stats("test", X_test, y_test)
    print(f"[data] Done in {time.perf_counter() - t0:.2f}s.", flush=True)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": feature_names,
    }


if __name__ == "__main__":
    t_main = time.perf_counter()
    if not DATA_CSV.exists():
        raise FileNotFoundError(f"Missing dataset: {DATA_CSV}")
    print(
        f"[data] Dataset file exists: {DATA_CSV} ({DATA_CSV.stat().st_size / (1024**2):.2f} MB)",
        flush=True,
    )
    splits = prepare_or_load_splits(force_rebuild=False)
    print(
        f"[data] Total features: {len(splits['feature_names'])}; "
        f"elapsed: {time.perf_counter() - t_main:.2f}s",
        flush=True,
    )
