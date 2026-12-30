# Credit Card Fraud Detection: IEEE Access Comparison & Banque Européenne 3D

A reproducible, leakage-free comparison of two *IEEE Access* credit card fraud detection papers on the European Credit Card dataset (`mlg-ulb/creditcardfraud`), complete with public Hugging Face model repositories, a local Gradio API, a verified zero-dependency JavaScript inference engine, and an interactive **Three.js 3D European Bank ("Banque Européenne 3D")** web app deployed free on both **Hugging Face Static Spaces** and **Vercel**.

## Citations
- **Paper A**: Jemai et al., *IEEE Access*, 2024 — Classical ML ensembles (`GaussianNB`, shallow `RandomForest`, shallow `XGBoost`) with Random Oversampling (ROS), Random Undersampling (RUS), and SMOTE.
- **Paper B**: Mienye & Sun, *IEEE Access*, 2023 — Deep learning stacking ensemble (`LSTM` + `GRU` base learners, `MLP` meta-learner) with SMOTE-ENN resampling and classical/neural baselines.
- **Dataset**: Kaggle — ULB Machine Learning Group (`mlg-ulb/creditcardfraud`), 284,807 transactions (`Time`, `V1`–`V28`, `Amount`, `Class`), 492 frauds (`0.1727%`).

## Live URLs & Model Repositories
| Resource | URL | Hosting / Notes |
|---|---|---|
| **Banque Européenne 3D (Standalone)** | https://huggingface.co/spaces/LibaMaknojia/ccfd-3d-frontend | Free HF Static Space (`sdk: static`), runs exact exported weights in-browser — zero subscription, zero external backend |
| **Banque Européenne 3D (Direct Host)** | https://libamaknojia-ccfd-3d-frontend.static.hf.space | Direct iframe host URL for the HF Static Space |
| **3D Frontend + Serverless API (Vercel)** | https://ccfd-fraud-arena.vercel.app | Optional Vercel Hobby deployment (`frontend/` + `/api/predict`, `/api/samples`) |
| **Model A Repository (HF Hub)** | https://huggingface.co/LibaMaknojia/ccfd-paper-a | Public scikit-learn model (`PaperA_RandomForest_SMOTE` + `scaler.joblib` + model card) |
| **Model B Repository (HF Hub)** | https://huggingface.co/LibaMaknojia/ccfd-paper-b | Public PyTorch stack (`lstm.pt`, `gru.pt`, `meta_mlp.joblib`, `models.py` + model card) |
| **Gradio Space URL (Placeholder)** | `https://libamaknojia-ccfd-comparison.hf.space` | *HF requires a PRO plan (`402 Payment Required`) for `cpu-basic` Gradio Spaces; local Gradio runs at `http://127.0.0.1:7860`* |

## Key Results Snapshot (Untouched 15% Test Set: 42,722 Rows, 74 Fraud)
| Model | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC | TP / FP / FN | Test Cost (€) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Model A (Improved)** — `XGBoost Tuned` | `0.254` | **0.8955** | 0.8108 | 0.8511 | **0.9746** | 0.8458 | `60 / 7 / 14` | **€4,302** |
| **Model B (Improved)** — `MLP (128, 64)` | `0.514` | 0.8788 | 0.7838 | 0.8286 | **0.9747** | 0.8504 | `58 / 8 / 16` | €4,572 |
| **Chief Model C (Improved)** — `Soft-Vote` | `0.473` | **0.9355** | 0.7838 | **0.8529** | **0.9747** | **0.8516** | `58 / 4 / 16` | €4,523 |
| Paper A Baseline — `RandomForest (SMOTE)` | `0.500` | 0.2123 | 0.8378 | 0.3388 | 0.9460 | 0.7286 | `62 / 230 / 12` | €5,626 |
| Paper B Baseline — `LSTM+GRU (SMOTE-ENN)` | `0.500` | 0.4013 | 0.8243 | 0.5398 | 0.9398 | 0.7119 | `61 / 91 / 13` | €4,703 |

*Browser-exported weights bundle (`weights.js`): **`0.493 MB`** combined, verified **`120/120` PASS** (`max diff ≤ 2.16e-6`) via `node parity_test.js`.*

For the full 21-baseline + improved CV ablation, 95% bootstrap CIs, and report-ready tables, see [report_notes.md](report_notes.md), [results/improvement_report.md](results/improvement_report.md), [results/comparison_with_papers.md](results/comparison_with_papers.md), and [ASSUMPTIONS.md](ASSUMPTIONS.md).

## Folder Structure
```text
data/                  # creditcard.csv, splits.npz, smoteenn_train.npz (gitignored)
models/                # scaler.joblib, paper_a/ (9 models), paper_b/ (raw & smoteenn) (gitignored)
results/               # metrics.csv, metrics.json, improved_metrics.csv, improved_ci.csv, improvement_report.md, 5 PNG plots
src/
  data.py              # Stratified 70/15/15 split & StandardScaler (Time, Amount only)
  models.py            # PyTorch FraudLSTM & FraudGRU definitions and train/predict helpers
  paper_a.py           # Paper A: 9 models + 5-fold KFold CV on training split
  paper_b.py           # Paper B: SMOTE-ENN cache, baselines, 10-fold OOF stacking
  evaluate.py          # Unified test evaluation, latency, plots, comparison report
  improve.py           # 5x3 RepeatedStratifiedKFold tuning, ablations, bootstrap CIs & calibration
  export_weights.py    # Exports baseline JS weights
  export_improved.py   # Exports improved A/B/Chief C + baselines (0.493 MB) & z-score stats
make_hard_cases.py     # Builds frontend/hard_cases.json from real test-split errors
parity_test.js         # Verifies 120/120 exact Python <-> JS parity (< 1e-4)
api/                   # Pure JS inference engine + Vercel Serverless Functions (/api/predict, /api/samples)
scripts/
  fetch_assets.mjs     # Build-time asset fetcher for Vercel deployments
hf_space/              # Local/Gradio app (app.py, requirements.txt, README.md, sample_transactions.json)
frontend/              # Rebuilt Banque Européenne 3D (bank.js, street.js, audio.js, compare.js, data.js, bank/, inference.js, weights.js, hard_cases.json)
push_to_hub.py         # Selects Paper A val-F1 winner, builds test-only samples, uploads both HF model repos
deploy_space.py        # Creates/uploads Gradio Space (clean fallback on HF 402 free-tier refusal)
deploy_frontend.py     # Creates/uploads free standalone HF Static Space (ccfd-3d-frontend)
test_api.py            # gradio_client verification script for /samples and /predict
check_leaks.py         # Scans repository text files for accidental secret/token patterns
ASSUMPTIONS.md         # All modeling, hardware, leakage-control, and deployment assumptions
paper_reported.json    # Reported metrics and qualitative claims from both IEEE Access papers
report_notes.md        # Structured notes & tables ready for a 6–10 page academic report
requirements.txt       # Exact versions of installed global Python packages used
```

## How to Run Each Script (Windows PowerShell)
No virtual environment is required — uses Python `3.11.0` with automatic GPU/CPU fallback. On a fresh machine, install PyTorch alongside `requirements.txt`.

```powershell
# Phase 1 — Data, Training, and Evaluation
python src/data.py                  # Check CSV, create stratified splits.npz & scaler.joblib
python src/paper_a.py               # 5-fold CV + train/save 9 Paper A models
python src/paper_b.py               # FAST=False (10 folds x 10 epochs on CUDA) + SMOTE-ENN cache
python src/evaluate.py              # Evaluate all 21 models, generate CSV/JSON/plots/report

# Phase 2 — Hub Upload & Local Gradio API
huggingface-cli login               # CLI login only with a Write token (never hard-code tokens)
python push_to_hub.py               # Upload LibaMaknojia/ccfd-paper-a & LibaMaknojia/ccfd-paper-b
python hf_space/app.py              # Start local Gradio API on http://127.0.0.1:7860
python test_api.py http://127.0.0.1:7860   # Verify /samples & /predict endpoints

# Phase 3 — Weight Export & Local Banque Européenne 3D Bank Lobby
python src/export_weights.py        # Export exact JS weights (verified max_abs_diff = 5.4e-07)
cd frontend
python -m http.server 8000          # Open http://127.0.0.1:8000 (scores in the browser; add ?api=gradio to use local Gradio :7860)

# Security Check
cd ..
python check_leaks.py               # Scan repo for "hf_" and "token="
```

## How to Deploy
1. **Model Repositories (Hugging Face Hub — free)**:
   ```powershell
   huggingface-cli login
   python push_to_hub.py
   ```
2. **Gradio Space (optional — requires HF PRO on accounts gated by `402 Payment Required`)**:
   ```powershell
   python deploy_space.py
   ```
3. **Standalone 3D Frontend (Hugging Face Static Space — free for everyone)**:
   ```powershell
   python deploy_frontend.py
   ```
   `frontend/README.md` includes the required `sdk: static` YAML header, and `frontend/inference.js` + `frontend/weights.js` run exact inference inside the browser with no external backend.
4. **Vercel (optional — free Hobby plan with Serverless API)**:
   `vercel.json` serves `frontend/` statically and exposes `api/predict.js` (`POST /api/predict`) and `api/samples.js` (`GET /api/samples`) using `api/inference.js`.

## Security Notes
- `data/`, `models/`, and `.env` are excluded via `.gitignore`.
- No tokens or passwords are hard-coded anywhere in the codebase; all Hugging Face authentication uses the local CLI session only.
- `check_leaks.py` verifies the repository before publishing (only benign folder/function-name matches such as `hf_space` and `hf_hub_download` should appear).
