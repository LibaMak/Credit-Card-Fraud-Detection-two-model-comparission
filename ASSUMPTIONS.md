# Engineering Assumptions

Where either IEEE Access paper omits an implementation detail, this project uses a deterministic, reproducible, leakage-free choice documented below.

## 1. Data Preparation & Splitting (`src/data.py`)
- **Feature order**: `[Time, V1, V2, ..., V28, Amount]` (30 features, stored as `float32`). `Class` is the binary target (`1` = fraud, `0` = legitimate).
- **Split strategy**: Stratified 70% train / 15% validation / 15% test with `random_state=42`.
- **Scaling**: `StandardScaler` fit on the **training split only**, applied to `Time` and `Amount` only (`V1..V28` are already PCA-transformed). Saved to `models/scaler.joblib`.
- **Resampling placement**: All resampling strategies (Random Oversampling, Random Undersampling, SMOTE, SMOTE-ENN) are applied strictly to the **training split** (or strictly inside each training fold during cross-validation). Validation and test splits remain completely untouched and retain the real-world ~0.173% fraud prevalence.

## 2. Paper A — Jemai et al., IEEE Access 2024 (`src/paper_a.py`)
- **Dataset**: European credit card dataset (`data/creditcard.csv`) only.
- **Models**:
  - `GaussianNB()` (scikit-learn defaults)
  - `RandomForestClassifier(n_estimators=5, max_samples=0.2, max_features=0.3, max_depth=3, random_state=42, n_jobs=-1)`
  - `XGBClassifier(n_estimators=5, max_depth=3, random_state=42, eval_metric="logloss", n_jobs=-1)`
- **Resampling**: `RandomOverSampler(random_state=42)`, `RandomUnderSampler(random_state=42)`, and `SMOTE(random_state=42)` (default `k_neighbors=5`).
- **5-fold Cross-Validation**: `KFold(n_splits=5, shuffle=True, random_state=42)` on the training split. Shuffling is enabled because `Time` is monotonically ordered in the raw CSV; without shuffling, folds would cover disjoint time windows with skewed fraud counts. Resampling occurs strictly inside each training fold and validation folds are left unresampled.
- **Random seeds**: `random_state=42` used for all stochastic classifiers and samplers for reproducibility.

## 3. Paper B — Mienye & Sun, IEEE Access 2023 (`src/models.py`, `src/paper_b.py`)
- **Sequence framing for RNNs**: Each transaction row's 30 features (`Time, V1..V28, Amount`) are treated as a univariate sequence of **30 time steps with 1 feature** (`shape = (batch_size, 30, 1)`).
- **Base learner architectures (PyTorch)**:
  - `nn.LSTM(input_size=1, hidden_size=64, num_layers=1, batch_first=True)` followed by `nn.Linear(64, 1)` + `nn.Sigmoid()` on the last timestep output.
  - `nn.GRU(input_size=1, hidden_size=64, num_layers=1, batch_first=True)` followed by `nn.Linear(64, 1)` + `nn.Sigmoid()` on the last timestep output.
  - Optimizer: `Adam(lr=1e-3)`, Loss: `nn.BCELoss()`, Batch size: `512`.
- **SMOTE-ENN**: `SMOTEENN(smote=SMOTE(random_state=42), enn=EditedNearestNeighbours(sampling_strategy="all", n_neighbors=3, n_jobs=-1), random_state=42, n_jobs=-1)` applied strictly to the training split and cached to `data/smoteenn_train.npz`. (`sampling_strategy="all"` is required when passing a custom `EditedNearestNeighbours` instance, matching `SMOTEENN`'s internal default.)
- **Stacking protocol**:
  - `StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)` generates out-of-fold (OOF) probability predictions from `LSTM` and `GRU` on the regime's training set (raw or SMOTE-ENN).
  - Meta-learner: `MLPClassifier(hidden_layer_sizes=(16,), max_iter=500, random_state=42)` trained on the 2 OOF probability columns `[p_lstm, p_gru]`.
  - After fitting the meta-learner, `LSTM` and `GRU` are retrained once on the full training data for that regime. These final base models serve both as the standalone `LSTM`/`GRU` baselines and as the base learners feeding the stacking ensemble.
- **Stacking in both regimes**: Trained both WITHOUT resampling (`raw`) and WITH SMOTE-ENN (`smoteenn`) so results can be compared directly against both reported tables in Paper B.
- **Baseline scikit-learn hyperparameters** (not fully specified in the prompt):
  - `AdaBoostClassifier(n_estimators=50, random_state=42)`
  - `RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)`
  - `MLPClassifier(hidden_layer_sizes=(64,), max_iter=200, early_stopping=True, n_iter_no_change=10, random_state=42)`
- **FAST vs Full mode**: `FAST=True` runs 3 folds and 3 epochs (used only for initial pipeline verification, where `LSTM_Raw` collapsed at 3 epochs). The final Phase 1 models were trained with **`FAST=False` (10 folds, 10 epochs)** on CUDA using standard unweighted `BCELoss` — no gradient clipping, higher epoch count, or `pos_weight` was needed once trained for 10 epochs (`LSTM_Raw` broke through the `0.0127` constant-prior plateau at epoch 4–5). Optional `RAW_EPOCHS`, `RAW_GRAD_CLIP`, and `RAW_POS_WEIGHT` controls exist in `src/paper_b.py` and remain `None`.
- **Random seeds**: Base seed `42`, offset deterministically per fold/model so runs are reproducible while keeping fold initializations distinct.

## 4. Hardware, PyTorch Backend & Evaluation (`src/evaluate.py`)
- **PyTorch CUDA backend**: The host laptop has an NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM). PyTorch runs with CUDA acceleration (`torch.cuda.is_available() == True`), falling back to CPU only if CUDA is unavailable. XGBoost also supports CUDA inference via `device="cuda"` on the booster.
- **GPU inference timing (`inference_ms_gpu`)**: Measured on CUDA (with `torch.cuda.synchronize()`) for PyTorch models (`LSTM`, `GRU`, `Ensemble`) and via `device="cuda"` on the booster for XGBoost models; reported as `null` for CPU-only scikit-learn estimators.
- **Threshold**: Fixed classification threshold of `0.5` for all 21 models.
- **Inference latency**: Measured on the first 1,000 test samples (`X_test[:1000]`) using 1 warmup call followed by 5 timed repeats, reported as milliseconds per sample.
- **Model size**: On-disk serialized artifact size in MB (`joblib` / `.pt` `state_dict`). For stacking ensembles, model size is the sum of `lstm_{regime}.pt`, `gru_{regime}.pt`, and `meta_{regime}.joblib`.

## 5. Phase 2 — Hugging Face Deployment (`push_to_hub.py`, `hf_space/app.py`)
- **Paper A deployed model**: `paper_a_rf_smote.joblib` (`RandomForestClassifier` with SMOTE) — selected strictly by highest F1 on the validation split (`val_F1 = 0.3245`, `val_ROC-AUC = 0.9704`).
- **Paper B deployed model**: `PaperB_Ensemble_SMOTEENN` (`lstm_smoteenn.pt`, `gru_smoteenn.pt`, `meta_smoteenn.joblib`) — Paper B's proposed SMOTE-ENN stacking architecture (10 folds × 10 epochs on CUDA). Both SMOTE-ENN and Raw stacking test metrics are documented in the model card.
- **Sample transactions (`hf_space/sample_transactions.json`)**: Contains 20 fraud and 20 normal rows sampled deterministically (`rng(42)`) from the **untouched test split only**. `Time` and `Amount` are inverse-transformed back to raw scale using `models/scaler.joblib` so the Space `/predict` endpoint applies `scaler.transform()` exactly once (matching live raw user input).
- **Space inference device**: Both models load and execute on CPU (`map_location="cpu"`) inside the Gradio app.

## 6. Free Live Deployment — Verified JS Inference Engine on Vercel
- **Why Vercel Serverless Functions**: Hugging Face requires a PRO subscription for `cpu-basic` Gradio/Docker Spaces (`402 Payment Required`), while Vercel Hobby and Hugging Face model repos & Static Spaces are free. Because the deployed models are compact (~162 KB exported weights), `src/export_weights.py` exports exact `StandardScaler`, Paper A 5-tree `RandomForestClassifier`, Paper B `nn.LSTM(1,64)` / `nn.GRU(1,64)` `float32` weights (base64), and `MLP(16,)` meta-learner parameters to `api/weights.js`.
- **Exact parity verification**: `api/inference.js` was verified against Python (`PyTorch` + `scikit-learn`) across all 40 test transactions in `frontend/sample_transactions.json`: **40/40 label agreement** at threshold `0.5`, with `max_abs_diff`: Paper A `4.9e-07`, Paper B Ensemble `4.8e-07`, LSTM `4.8e-07`, GRU `5.4e-07` (`< 1e-5`).
- **Dual-mode API routing (`frontend/api.js`)**: Automatically uses local Gradio (`http://127.0.0.1:7860`) when opened on `localhost`/`127.0.0.1`, and same-origin Vercel Serverless Functions (`/api/predict`, `/api/samples`) when deployed at `https://ccfd-fraud-arena.vercel.app`.
- **Build-time asset staging**: `scripts/fetch_assets.mjs` pulls exported assets from `LibaMaknojia/ccfd-paper-b/web_assets` during the Vercel build (with lazy server-side fallback in `api/inference.js` and `api/samples.js`).
- **Standalone Hugging Face Static Space**: `frontend/weights.js` and `frontend/inference.js` are also bundled directly inside `frontend/` so the free Hugging Face Static Space (`LibaMaknojia/ccfd-3d-frontend`, `sdk: static`) runs 100% standalone in `"browser"` mode on CPU with zero external backend dependency and no paid subscription.
