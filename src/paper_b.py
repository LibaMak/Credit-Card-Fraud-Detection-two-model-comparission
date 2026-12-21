"""Paper B: Mienye & Sun, IEEE Access 2023.

Pipeline:
a) SMOTE-ENN on training data (ENN n_neighbors=3), cached to data/smoteenn_train.npz.
b) PyTorch base learners: nn.LSTM and nn.GRU (hidden=64, 1 layer, Linear+Sigmoid,
   Adam lr=1e-3, BCE loss, batch=512, CUDA with CPU fallback).
   Each row's 30 features are reshaped as a sequence of (30, 1).
c) Stacking: StratifiedKFold out-of-fold probabilities of LSTM & GRU ->
   sklearn MLPClassifier(hidden_layer_sizes=(16,), max_iter=500) meta-learner.
   Then retrain LSTM & GRU once on the full regime training set as final base learners.
d) Baselines trained WITHOUT resampling and WITH SMOTE-ENN:
   AdaBoost, RandomForest, MLP, LSTM, GRU (+ Stacking Ensemble in both regimes).
e) FAST=True -> 3 folds, 3 epochs; FAST=False (or --full CLI flag) -> 10 folds, 10 epochs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from imblearn.combine import SMOTEENN
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import EditedNearestNeighbours
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data import RANDOM_STATE, prepare_or_load_splits
from src.models import get_device, predict_proba_rnn, save_rnn_state, train_rnn_model

FAST = False  # True: 3 folds, 3 epochs; False: 10 folds, 10 epochs
BATCH_SIZE = 512
LR = 1e-3

# Optional raw-regime RNN stabilization controls (SMOTE-ENN stays unweighted BCE)
RAW_EPOCHS: int | None = None  # None -> uses `epochs` (10 when FAST=False)
RAW_GRAD_CLIP: float | None = None
RAW_POS_WEIGHT: float | None = None

SMOTEENN_CACHE = PROJECT_ROOT / "data" / "smoteenn_train.npz"
MODELS_DIR = PROJECT_ROOT / "models" / "paper_b"
RUN_CONFIG_PATH = MODELS_DIR / "run_config.json"


def load_or_build_smoteenn(
    X_train: np.ndarray, y_train: np.ndarray, force_rebuild: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    if SMOTEENN_CACHE.exists() and not force_rebuild:
        t0 = time.perf_counter()
        print(f"[paper_b] Loading cached SMOTE-ENN from {SMOTEENN_CACHE} ...", flush=True)
        raw = np.load(SMOTEENN_CACHE)
        X_res = raw["X"].astype(np.float32)
        y_res = raw["y"].astype(np.int64)
        print(
            f"[paper_b] Loaded SMOTE-ENN: X={X_res.shape}, "
            f"legit={int(np.sum(y_res == 0)):,}, fraud={int(np.sum(y_res == 1)):,} "
            f"({time.perf_counter() - t0:.2f}s)",
            flush=True,
        )
        return X_res, y_res

    t0 = time.perf_counter()
    print(
        "[paper_b] Running SMOTE-ENN on training split "
        "(ENN n_neighbors=3, random_state=42) ...",
        flush=True,
    )
    sampler = SMOTEENN(
        smote=SMOTE(random_state=RANDOM_STATE),
        enn=EditedNearestNeighbours(
            sampling_strategy="all", n_neighbors=3, n_jobs=-1
        ),
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    X_res, y_res = sampler.fit_resample(X_train, y_train)
    X_res = np.asarray(X_res, dtype=np.float32)
    y_res = np.asarray(y_res, dtype=np.int64)

    SMOTEENN_CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SMOTEENN_CACHE, X=X_res, y=y_res)
    print(
        f"[paper_b] Saved SMOTE-ENN cache -> {SMOTEENN_CACHE} "
        f"(shape={X_res.shape}, legit={int(np.sum(y_res == 0)):,}, "
        f"fraud={int(np.sum(y_res == 1)):,}, elapsed={time.perf_counter() - t0:.1f}s)",
        flush=True,
    )
    return X_res, y_res


def train_regime(
    regime: str,
    X_reg: np.ndarray,
    y_reg: np.ndarray,
    n_folds: int,
    epochs: int,
    device: torch.device,
    skip_sklearn: bool = False,
    grad_clip: float | None = None,
    pos_weight: float | None = None,
) -> None:
    t_reg = time.perf_counter()
    print(
        f"\n================ [paper_b] Regime: {regime.upper()} "
        f"(samples={len(y_reg):,}, fraud={int(np.sum(y_reg == 1)):,}, "
        f"folds={n_folds}, epochs={epochs}, grad_clip={grad_clip}, "
        f"pos_weight={pos_weight}) ================",
        flush=True,
    )

    # 1) Sklearn baselines
    if skip_sklearn:
        required = [MODELS_DIR / f"{k}_{regime}.joblib" for k in ("adaboost", "rf", "mlp")]
        missing = [p.name for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"--skip-sklearn requested for {regime}, but missing: {missing}"
            )
        print(
            f"  [{regime}] Skipping sklearn baselines (--skip-sklearn; reusing saved joblib files).",
            flush=True,
        )
    else:
        sklearn_models = {
            "adaboost": AdaBoostClassifier(n_estimators=50, random_state=RANDOM_STATE),
            "rf": RandomForestClassifier(
                n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
            ),
            "mlp": MLPClassifier(
                hidden_layer_sizes=(64,),
                max_iter=200,
                early_stopping=True,
                n_iter_no_change=10,
                random_state=RANDOM_STATE,
            ),
        }

        for key, clf in sklearn_models.items():
            t_m = time.perf_counter()
            print(f"  [{regime}] Training baseline {key.upper()} ...", flush=True)
            clf.fit(X_reg, y_reg)
            out_path = MODELS_DIR / f"{key}_{regime}.joblib"
            joblib.dump(clf, out_path)
            size_mb = out_path.stat().st_size / (1024**2)
            print(
                f"  [{regime}] Saved {out_path.name} ({size_mb:.4f} MB) "
                f"in {time.perf_counter() - t_m:.2f}s",
                flush=True,
            )

    # 2) StratifiedKFold out-of-fold predictions for LSTM and GRU stacking
    print(
        f"  [{regime}] Generating {n_folds}-fold OOF predictions for LSTM & GRU ...",
        flush=True,
    )
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_STATE)
    oof_preds = np.zeros((len(y_reg), 2), dtype=np.float32)

    regime_seed_offset = 0 if regime == "raw" else 1000
    t_oof = time.perf_counter()
    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X_reg, y_reg), start=1):
        print(
            f"  [{regime}] OOF fold {fold_idx}/{n_folds} "
            f"(train={len(tr_idx):,}, val={len(va_idx):,})",
            flush=True,
        )
        X_tr, y_tr = X_reg[tr_idx], y_reg[tr_idx]
        X_va = X_reg[va_idx]

        lstm_fold = train_rnn_model(
            "lstm",
            X_tr,
            y_tr,
            epochs=epochs,
            batch_size=BATCH_SIZE,
            lr=LR,
            seed=RANDOM_STATE + regime_seed_offset + fold_idx * 10 + 1,
            device=device,
            label=f"{regime} fold {fold_idx}/{n_folds}",
            grad_clip=grad_clip,
            pos_weight=pos_weight,
        )
        oof_preds[va_idx, 0] = predict_proba_rnn(
            lstm_fold, X_va, batch_size=BATCH_SIZE, device=device
        )

        gru_fold = train_rnn_model(
            "gru",
            X_tr,
            y_tr,
            epochs=epochs,
            batch_size=BATCH_SIZE,
            lr=LR,
            seed=RANDOM_STATE + regime_seed_offset + fold_idx * 10 + 2,
            device=device,
            label=f"{regime} fold {fold_idx}/{n_folds}",
            grad_clip=grad_clip,
            pos_weight=pos_weight,
        )
        oof_preds[va_idx, 1] = predict_proba_rnn(
            gru_fold, X_va, batch_size=BATCH_SIZE, device=device
        )

    print(
        f"  [{regime}] OOF generation complete in {time.perf_counter() - t_oof:.1f}s "
        f"(mean LSTM={oof_preds[:, 0].mean():.4f}, mean GRU={oof_preds[:, 1].mean():.4f})",
        flush=True,
    )

    # Train MLP meta-learner on 2 OOF probability features
    t_meta = time.perf_counter()
    print(f"  [{regime}] Training stacking meta-learner MLP(16,) ...", flush=True)
    meta = MLPClassifier(
        hidden_layer_sizes=(16,), max_iter=500, random_state=RANDOM_STATE
    )
    meta.fit(oof_preds, y_reg)
    meta_path = MODELS_DIR / f"meta_{regime}.joblib"
    joblib.dump(meta, meta_path)
    meta_size = meta_path.stat().st_size / (1024**2)
    print(
        f"  [{regime}] Saved {meta_path.name} ({meta_size:.4f} MB) "
        f"in {time.perf_counter() - t_meta:.2f}s",
        flush=True,
    )

    # 3) Retrain final LSTM and GRU once on the full regime training set
    print(
        f"  [{regime}] Retraining final LSTM & GRU on full {regime} training set ...",
        flush=True,
    )
    lstm_final = train_rnn_model(
        "lstm",
        X_reg,
        y_reg,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        lr=LR,
        seed=RANDOM_STATE + regime_seed_offset + 901,
        device=device,
        label=f"{regime} FINAL",
        grad_clip=grad_clip,
        pos_weight=pos_weight,
    )
    lstm_path = MODELS_DIR / f"lstm_{regime}.pt"
    save_rnn_state(lstm_final, lstm_path)
    print(
        f"  [{regime}] Saved {lstm_path.name} ({lstm_path.stat().st_size / (1024**2):.4f} MB)",
        flush=True,
    )

    gru_final = train_rnn_model(
        "gru",
        X_reg,
        y_reg,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        lr=LR,
        seed=RANDOM_STATE + regime_seed_offset + 902,
        device=device,
        label=f"{regime} FINAL",
        grad_clip=grad_clip,
        pos_weight=pos_weight,
    )
    gru_path = MODELS_DIR / f"gru_{regime}.pt"
    save_rnn_state(gru_final, gru_path)
    print(
        f"  [{regime}] Saved {gru_path.name} ({gru_path.stat().st_size / (1024**2):.4f} MB)",
        flush=True,
    )

    print(
        f"  [{regime}] Regime finished in {time.perf_counter() - t_reg:.1f}s.",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper B training & stacking")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Override FAST=True and run full mode (10 folds, 10 epochs).",
    )
    parser.add_argument(
        "--rebuild-smoteenn",
        action="store_true",
        help="Recompute data/smoteenn_train.npz even if cached.",
    )
    parser.add_argument(
        "--skip-raw",
        action="store_true",
        help="Skip retraining raw regime if its models are already saved.",
    )
    parser.add_argument(
        "--skip-smoteenn",
        action="store_true",
        help="Skip retraining smoteenn regime if its models are already saved.",
    )
    parser.add_argument(
        "--skip-sklearn",
        action="store_true",
        help="Skip retraining AdaBoost/RF/MLP baselines and reuse saved joblib files.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    fast_mode = False if args.full else FAST
    n_folds = 3 if fast_mode else 10
    epochs = 3 if fast_mode else 10
    raw_epochs = RAW_EPOCHS if RAW_EPOCHS is not None else epochs

    device = get_device()
    dev_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(
        f"[paper_b] Starting Paper B pipeline (Mienye & Sun, 2023) | "
        f"FAST={fast_mode} ({n_folds} folds, epochs={epochs}, raw_epochs={raw_epochs}, "
        f"raw_grad_clip={RAW_GRAD_CLIP}, raw_pos_weight={RAW_POS_WEIGHT}) | "
        f"torch={torch.__version__} | device={device} ({dev_name})",
        flush=True,
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    run_cfg = {
        "fast_mode": fast_mode,
        "n_folds": n_folds,
        "epochs": epochs,
        "raw_epochs": raw_epochs,
        "raw_grad_clip": RAW_GRAD_CLIP,
        "raw_pos_weight": RAW_POS_WEIGHT,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": str(device),
        "device_name": dev_name,
    }
    RUN_CONFIG_PATH.write_text(json.dumps(run_cfg, indent=2), encoding="utf-8")

    splits = prepare_or_load_splits(force_rebuild=False)
    X_train = splits["X_train"]
    y_train = splits["y_train"]

    if not args.skip_raw:
        train_regime(
            "raw",
            X_train,
            y_train,
            n_folds=n_folds,
            epochs=raw_epochs,
            device=device,
            skip_sklearn=args.skip_sklearn,
            grad_clip=RAW_GRAD_CLIP,
            pos_weight=RAW_POS_WEIGHT,
        )
    else:
        print("[paper_b] Skipping raw regime (--skip-raw specified).", flush=True)

    if not args.skip_smoteenn:
        X_res, y_res = load_or_build_smoteenn(
            X_train, y_train, force_rebuild=args.rebuild_smoteenn
        )
        train_regime(
            "smoteenn",
            X_res,
            y_res,
            n_folds=n_folds,
            epochs=epochs,
            device=device,
            skip_sklearn=args.skip_sklearn,
            grad_clip=None,
            pos_weight=None,
        )
    else:
        print(
            "[paper_b] Skipping smoteenn regime (--skip-smoteenn specified).",
            flush=True,
        )

    print(
        f"\n[paper_b] Complete! All Paper B artifacts saved in {MODELS_DIR}. "
        f"Total elapsed: {time.perf_counter() - t0:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
