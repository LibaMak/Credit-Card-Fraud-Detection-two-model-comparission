# Report Notes — Comparative Study of Two *IEEE Access* Credit Card Fraud Detection Papers

> Ready-to-paste structured notes, tables, experimental setup, assumptions, figures guide, and discussion points for a **6–10 page academic report** and viva defense.

---

## 1. Executive Summary
This project reproduces, benchmarks, and deploys two *IEEE Access* credit card fraud detection methods under a **single, strictly leak-free experimental protocol** on the European Credit Card Fraud dataset (`mlg-ulb/creditcardfraud`, 284,807 transactions, 492 frauds = `0.1727%`):
- **Paper A (Jemai et al., *IEEE Access* 2024)**: Classical machine learning classifiers (`GaussianNB`, shallow `RandomForest`, shallow `XGBoost`) combined with Random Oversampling (ROS), Random Undersampling (RUS), and SMOTE.
- **Paper B (Mienye & Sun, *IEEE Access* 2023)**: Deep learning stacking ensemble combining single-layer PyTorch `LSTM(64)` and `GRU(64)` base learners with an `MLP(16,)` meta-learner trained on out-of-fold probabilities, evaluated both without resampling (`Raw`) and with `SMOTE-ENN`.

Both winning models are deployed publicly at **$0 cost**:
- Public model weights and model cards on **Hugging Face Hub** (`LibaMaknojia/ccfd-paper-a`, `LibaMaknojia/ccfd-paper-b`).
- Interactive Three.js 3D **"Fraud Arena"** visualization with pure JS inference verified to `max_abs_diff = 5.4e-07` against PyTorch/scikit-learn, hosted **standalone on Hugging Face Static Spaces** (`https://huggingface.co/spaces/LibaMaknojia/ccfd-3d-frontend`) and mirrored with **Vercel Serverless API routes** (`https://ccfd-fraud-arena.vercel.app`).

---

## 2. Two-Paper Comparison Table

| Dimension | Paper A — Jemai et al. (*IEEE Access*, 2024) | Paper B — Mienye & Sun (*IEEE Access*, 2023) |
|---|---|---|
| **Problem Formulation** | Binary imbalanced classification (`Class=1` fraud vs `Class=0` legitimate) comparing classical models across resampling methods. | Binary imbalanced classification improving minority recall and overall discrimination via deep recurrent stacking and hybrid resampling. |
| **Core Method & Architecture** | `GaussianNB` (defaults); `RandomForestClassifier(n_estimators=5, max_samples=0.2, max_features=0.3, max_depth=3)`; `XGBClassifier(n_estimators=5, max_depth=3)`. Deployed winner (highest val F1): `RandomForest + SMOTE`. | PyTorch `nn.LSTM(1, 64)` + `nn.GRU(1, 64)` (`Linear(64,1)` + `Sigmoid`, `Adam lr=1e-3`, `BCELoss`, `batch_size=512`), 10-fold `StratifiedKFold` OOF probabilities stacked into `MLPClassifier((16,), max_iter=500)`. Baselines: `AdaBoost`, `RandomForest(100)`, `MLP(64)`, `LSTM`, `GRU`. |
| **Dataset & Input Representation** | European Credit Card Fraud (`data/creditcard.csv`, 284,807 × 31, 0 nulls; features `Time`, `V1`–`V28`, `Amount`). Tabular 30-D vector. | Same European dataset (`284,807 × 31`). Each transaction's 30 tabular features reshaped as a univariate sequence `(seq_len=30, input_size=1)`. |
| **Imbalance Handling** | ROS, RUS, and SMOTE applied strictly inside training data / training CV folds (never validation or test). | **SMOTE-ENN** (`SMOTE` + `EditedNearestNeighbours(sampling_strategy="all", n_neighbors=3)`) strictly on the training split (`198,688` legit / `199,020` fraud; 332 noisy majority points removed). Also evaluated without resampling (`Raw`). |
| **Evaluation Metrics** | Precision, Recall (Sensitivity), F1, Specificity, ROC-AUC, PR-AUC, Accuracy, 5-fold `KFold` CV scores, CPU/GPU latency, model size. | Same unified test-set metrics at threshold `0.5`, directly compared against published Sensitivity, Specificity, and ROC-AUC. |
| **Reported Results in Paper** | No numeric table. Qualitative: **XGBoost best**, **Naive Bayes worst** (best NB accuracy `0.86` with SMOTE), **SMOTE best strategy**, **RUS worst strategy**. | **Raw:** Ensemble Sens `0.905` / Spec `0.966` / AUC `0.920` (AdaBoost `0.775/0.930/0.810`, RF `0.802/0.931/0.820`, MLP `0.729/0.910/0.770`, LSTM `0.771/0.920/0.810`, GRU `0.734/0.915/0.790`). **SMOTE-ENN:** Ensemble **`1.000 / 0.997 / 1.000`** (AdaBoost `0.966/0.984/0.980`, RF `0.945/0.961/0.940`, MLP `0.928/0.952/0.930`, LSTM `0.940/0.971/0.940`, GRU `0.952/0.960/0.950`). |
| **Our Reproduced Test Results (Deployed Models, thr=0.5)** | `RandomForest (SMOTE)`: Prec **`0.2123`**, Rec **`0.8378`**, F1 **`0.3388`**, Spec **`0.9946`**, ROC-AUC **`0.9460`**, PR-AUC **`0.7286`**, Acc `0.9943`. *(Note: Paper A `GaussianNB+SMOTE` Acc `0.9761` vs reported `0.8600`.)* | `Ensemble (SMOTE-ENN)`: Prec **`0.4013`**, Rec **`0.8243`**, F1 **`0.5398`**, Spec **`0.9979`**, ROC-AUC **`0.9398`**, PR-AUC **`0.7119`**, Acc `0.9976`. *(Reference `Ensemble (Raw)`: Prec `0.9063`, Rec `0.7838`, F1 **`0.8406`**, Spec `0.9999`, ROC-AUC `0.9436`, PR-AUC `0.7575`.)* |
| **Model Size & Compute Cost** | Training: **~37.6 s** total for all 9 models + 5-fold CV on CPU. Deployed RF size: **`0.0090 MB`** (9 KB). Inference: **`0.0194 ms/sample` CPU** (no GPU needed). | Training (`FAST=False`, 10×10): **~19 min 18 s** with GPU acceleration for both Raw & SMOTE-ENN RNN stacking (+ `179.5 s` SMOTE-ENN caching + sklearn baselines). Ensemble size: **`0.1286 MB`**. Inference: **`0.0382 ms/sample` CPU**, **`0.0040 ms/sample` GPU**. |
| **Strengths** | Extremely lightweight, fast CPU training & inference, interpretable decision trees, strong recall (`0.8378`), SMOTE consistently outperforms RUS. | Stacking improves precision and F1 over both base learners in both regimes (`Raw`: `0.8406 > 0.8286 / 0.8345`; `SMOTE-ENN`: `0.5398 > 0.3563 / 0.3948`). High specificity (`0.9979`–`0.9999`). |
| **Limitations** | Very shallow depth (`n_estimators=5, max_depth=3`) caps precision (`0.2123`, `230` false alarms vs `62` caught frauds on test set). Paper lacks a numeric summary table. | Arbitrary sequential ordering of PCA components `V1`–`V28` is not a natural time series. Gap vs. reported `1.000` AUC suggests likely resampling-before-splitting leakage in the original study. Higher training compute and lower precision under SMOTE-ENN (`91` FP vs `6` FP raw). |

---

## 3. Experimental Setup
- **Experimental setup**: `RepeatedStratifiedKFold(5×3)` strictly on `train+val` (`242,085 × 30`, `418` frauds); untouched 15% test split (`42,722 × 30`, `74` frauds) evaluated once.
- **Software stack** (Python `3.11.0`): `torch==2.14.1+cu126`, `scikit-learn==1.7.2`, `xgboost==3.2.0`, `imbalanced-learn==0.14.2`, `pandas==2.3.3`, `numpy==2.2.6`, `scipy==1.16.3`, `matplotlib==3.10.7`, `joblib==1.5.2`, `gradio==5.49.1`, `huggingface-hub==0.36.0`.
- **Dataset** (`data/creditcard.csv`):
  - Shape: `(284807, 31)`, `0` missing values, `284,315` legitimate (`99.8273%`), `492` fraud (`0.1727%`).
  - Features: `Time`, PCA components `V1`–`V28`, `Amount`. Target: `Class`.
- **Stratified Split** (`random_state=42`, cached in `data/splits.npz`):
  - **Train (70%)**: `199,364` rows, `344` fraud (`0.1725%`)
  - **Validation (15%)**: `42,721` rows, `74` fraud (`0.1732%`) — used only to select the Paper A deployment winner.
  - **Test (15%)**: `42,722` rows, `74` fraud (`0.1732%`) — completely untouched during scaling, resampling, CV, and training.
- **Scaling**: `StandardScaler` fit strictly on training `Time` and `Amount` columns only (`models/scaler.joblib`).
- **Benchmarking Protocol (`src/evaluate.py`)**:
  - Single fixed classification threshold of **`0.5`** across all 21 models.
  - Latency measured on the first `1,000` test rows (`1` warmup + `5` timed repeats) on CPU and CUDA GPU (`torch.cuda.synchronize()` for PyTorch; `device="cuda"` booster for XGBoost; `N/A` for CPU-only scikit-learn estimators).
  - Model size = exact serialized on-disk MB (for ensembles: sum of `lstm_*.pt` + `gru_*.pt` + `meta_*.joblib`).

---

## 4. Key Engineering Assumptions & Methodological Lessons
1. **Resampling placement (leakage prevention)**: All resampling (ROS, RUS, SMOTE, SMOTE-ENN) is fit strictly on the training split (or inside each CV training fold). Validation and test splits preserve the real-world `0.173%` class prevalence.
2. **Shuffled K-Fold in Paper A**: `KFold(n_splits=5, shuffle=True, random_state=42)` was used because `Time` is monotonically ordered in the raw CSV.
3. **ENN `sampling_strategy="all"` bug caught & fixed**: Passing a custom `EditedNearestNeighbours(n_neighbors=3)` instance to `SMOTEENN` without `sampling_strategy="all"` silently defaulted to `"auto"` (a no-op on a 50/50 tie!). Setting `sampling_strategy="all"` matched `SMOTEENN`'s internal default and removed 332 noisy majority samples (`198,688` legit / `199,020` fraud).
4. **RNN sequence framing**: Each 30-feature row is treated as `(seq_len=30, input_size=1)` for PyTorch `LSTM(64)` and `GRU(64)`.
5. **`FAST=True` collapse vs `FAST=False` recovery (great viva finding!)**:
   - In the initial `FAST=True` verification run (3 folds × 3 epochs), `PaperB_LSTM_Raw` remained stuck on the constant-prior BCE plateau (`loss ≈ 0.0127`) and collapsed to **recall `0.0000`** at threshold `0.5`.
   - Switching to **`FAST=False` (10 folds × 10 epochs)** on CUDA allowed `LSTM_Raw` to break through the plateau at **epoch 5** (`0.00803` → `0.00337` by epoch 10), raising recall from **`0.0000` → `0.7838`** (F1 **`0.8286`**) with standard unweighted `BCELoss` — no gradient clipping, extra epochs, or `pos_weight` needed.
6. **Baseline Paper B sklearn settings**: `AdaBoostClassifier(n_estimators=50)`, `RandomForestClassifier(n_estimators=100)`, `MLPClassifier(hidden_layer_sizes=(64,), max_iter=200, early_stopping=True)`.
7. **Deployment & JS parity**:
   - Paper A deployed model selected by **highest validation F1**: `PaperA_RandomForest_SMOTE` (`val_F1 = 0.3245`, `val_AUC = 0.9704`).
   - Exact trained weights exported via `src/export_weights.py` into `weights.js` (`162.25 KB` base64 `float32` tensors + tree arrays + MLP matrices).
   - Verified against Python (`PyTorch` + `scikit-learn`) across all 40 test samples in `sample_transactions.json`: **`40/40` label agreement** and `max_abs_diff`: Paper A **`4.9e-07`**, Paper B **`4.8e-07`**, LSTM **`4.8e-07`**, GRU **`5.4e-07`** (`< 1e-5`).
   - Hugging Face rejected `cpu-basic` Gradio Space creation with `402 Payment Required` (PRO subscription required), while Model Repos and Static Spaces remain free. Bundling `inference.js` + `weights.js` in `frontend/` made the HF Static Space **100% standalone**, complemented by a live Vercel deployment (`https://ccfd-fraud-arena.vercel.app`) and a local Gradio app (`http://127.0.0.1:7860`).

---

## 5. Complete Results Summary (All 21 Models, Test Set = 42,722 Rows, 74 Fraud)

### 5.1 Paper A — Jemai et al. (*IEEE Access*, 2024)
| Model | Strategy | Test Acc | Test Prec | Test Rec | Test F1 | Test Spec | ROC-AUC | PR-AUC | CV Mean F1 | CV Mean AUC | CPU ms | GPU ms | Size (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GaussianNB | ROS | 0.9744 | 0.0542 | 0.8378 | 0.1018 | 0.9746 | 0.9546 | 0.0770 | 0.1054 | 0.9641 | 0.0005 | — | 0.0017 |
| GaussianNB | RUS | 0.9655 | 0.0406 | 0.8378 | 0.0775 | 0.9657 | 0.9534 | 0.0576 | 0.1069 | 0.9645 | 0.0006 | — | 0.0017 |
| GaussianNB | SMOTE | 0.9761 | 0.0579 | 0.8378 | 0.1083 | 0.9763 | 0.9530 | 0.0825 | 0.1121 | 0.9638 | 0.0005 | — | 0.0017 |
| RandomForest | ROS | 0.9861 | 0.0961 | 0.8378 | 0.1725 | 0.9863 | 0.9496 | 0.7190 | 0.1872 | 0.9690 | 0.0174 | — | 0.0088 |
| RandomForest | RUS | 0.9707 | 0.0469 | 0.8243 | 0.0888 | 0.9709 | 0.9470 | 0.3974 | 0.0827 | 0.9559 | 0.0170 | — | 0.0072 |
| **RandomForest** *(deployed)* | **SMOTE** | **0.9943** | **0.2123** | **0.8378** | **0.3388** | **0.9946** | **0.9460** | **0.7286** | **0.2841** | **0.9804** | **0.0194** | — | **0.0090** |
| XGBoost | ROS | 0.9851 | 0.0929 | 0.8649 | 0.1678 | 0.9853 | 0.9446 | 0.6110 | 0.1687 | 0.9785 | 0.0008 | 0.0019 | 0.0094 |
| XGBoost | RUS | 0.9680 | 0.0457 | 0.8784 | 0.0868 | 0.9682 | 0.9433 | 0.6391 | 0.0832 | 0.9770 | 0.0008 | 0.0014 | 0.0094 |
| XGBoost | SMOTE | 0.9820 | 0.0759 | 0.8378 | 0.1392 | 0.9823 | 0.9418 | 0.6618 | 0.1626 | 0.9804 | 0.0006 | 0.0013 | 0.0095 |

*Mean Test F1 by resampling strategy:* **SMOTE `0.1954`** > **ROS `0.1473`** > **RUS `0.0844`** (matching Paper A's qualitative ranking of strategies and Naive Bayes being worst on PR-AUC `0.058–0.083`; note that on our fixed shallow-tree settings `RandomForest+SMOTE` slightly edged `XGBoost+SMOTE` on test F1 and PR-AUC).

### 5.2 Paper B — Without Resampling (`Raw`, `FAST=False`: 10 Folds × 10 Epochs)
| Model | Our Sens | Paper Sens | Δ Sens | Our Spec | Paper Spec | Δ Spec | Our AUC | Paper AUC | Δ AUC | Prec | F1 | PR-AUC | CPU ms | GPU ms | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ensemble | 0.7838 | 0.905 | -0.1212 | 0.9999 | 0.966 | +0.0339 | 0.9436 | 0.920 | +0.0236 | 0.9063 | 0.8406 | 0.7575 | 0.0342 | 0.0040 | 0.1284 |
| AdaBoost | 0.6622 | 0.775 | -0.1128 | 0.9997 | 0.930 | +0.0697 | 0.9554 | 0.810 | +0.1454 | 0.7903 | 0.7206 | 0.6997 | 0.0076 | — | 0.0319 |
| RandomForest | 0.7838 | 0.802 | -0.0182 | 0.9999 | 0.931 | +0.0689 | 0.9308 | 0.820 | +0.1108 | 0.9508 | **0.8593** | 0.8267 | 0.0461 | — | 2.0882 |
| MLP | 0.7432 | 0.729 | +0.0142 | 0.9999 | 0.910 | +0.0899 | **0.9819** | 0.770 | +0.2119 | 0.9483 | 0.8333 | **0.8464** | 0.0008 | — | 0.0311 |
| LSTM | 0.7838 | 0.771 | +0.0128 | 0.9998 | 0.920 | +0.0798 | 0.9435 | 0.810 | +0.1335 | 0.8788 | 0.8286 | 0.7550 | 0.0189 | 0.0021 | 0.0681 |
| GRU | 0.7838 | 0.734 | +0.0498 | 0.9998 | 0.915 | +0.0848 | 0.9274 | 0.790 | +0.1374 | 0.8923 | 0.8345 | 0.7746 | 0.0241 | 0.0038 | 0.0515 |

### 5.3 Paper B — With SMOTE-ENN (`FAST=False`: 10 Folds × 10 Epochs)
| Model | Our Sens | Paper Sens | Δ Sens | Our Spec | Paper Spec | Δ Spec | Our AUC | Paper AUC | Δ AUC | Prec | F1 | PR-AUC | CPU ms | GPU ms | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ensemble** *(deployed)* | **0.8243** | 1.000 | -0.1757 | **0.9979** | 0.997 | +0.0009 | **0.9398** | 1.000 | -0.0602 | **0.4013** | **0.5398** | **0.7119** | **0.0382** | **0.0040** | **0.1286** |
| AdaBoost | 0.8649 | 0.966 | -0.1011 | 0.9752 | 0.984 | -0.0088 | 0.9462 | 0.980 | -0.0338 | 0.0570 | 0.1069 | 0.7581 | 0.0054 | — | 0.0319 |
| RandomForest | 0.8243 | 0.945 | -0.1207 | 0.9996 | 0.961 | +0.0386 | 0.9660 | 0.940 | +0.0260 | 0.8026 | 0.8133 | 0.8011 | 0.0366 | — | 12.3369 |
| MLP | 0.8108 | 0.928 | -0.1172 | 0.9993 | 0.952 | +0.0473 | 0.9621 | 0.930 | +0.0321 | 0.6667 | 0.7317 | 0.7203 | 0.0008 | — | 0.0313 |
| LSTM | 0.8378 | 0.940 | -0.1022 | 0.9950 | 0.971 | +0.0240 | 0.9355 | 0.940 | -0.0045 | 0.2263 | 0.3563 | 0.7342 | 0.0112 | 0.0021 | 0.0681 |
| GRU | 0.8243 | 0.952 | -0.1277 | 0.9959 | 0.960 | +0.0359 | 0.9377 | 0.950 | -0.0123 | 0.2596 | 0.3948 | 0.7157 | 0.0205 | 0.0017 | 0.0518 |

### 5.4 Figures Available for Report Insertion (`results/`)
1. `results/roc_paper_a.png` — *Fig. 1: Paper A test-set ROC curves across GaussianNB, RandomForest, and XGBoost under ROS, RUS, and SMOTE.*
2. `results/roc_paper_b.png` — *Fig. 2: Paper B test-set ROC curves comparing Raw (left) vs. SMOTE-ENN (right) training regimes.*
3. `results/roc_comparison_best.png` — *Fig. 3: Top-performing Paper A vs. Paper B ROC (left) and Precision–Recall (right) curves on the untouched 15% test split.*
4. `results/cm_paper_a.png` — *Fig. 4: 3×3 confusion matrix grid for Paper A models (threshold = 0.5).*
5. `results/cm_paper_b.png` — *Fig. 5: 2×6 confusion matrix grid for Paper B Raw and SMOTE-ENN models (threshold = 0.5).*

---

## 6. Critical Discussion Points for Report & Viva
1. **Why Paper B's published `1.000` Sensitivity / `1.000` AUC likely reflects leakage**: Achieving zero false negatives and `99.7%` specificity simultaneously on a `0.173%` fraud dataset is characteristic of applying SMOTE-ENN **before** train/test splitting, where synthetic minority neighbors derived from test points enter training and inflate evaluation scores. Under strict post-split resampling, SMOTE-ENN improves recall (`0.7838` → `0.8243`) at the realistic cost of extra false alarms (`6` → `91` FP).
2. **Why Accuracy is misleading on `creditcard.csv`**: A trivial classifier predicting `0` for every transaction achieves **`99.83%` accuracy** while detecting **0% of fraud**. Similarly, a `1%` false-positive rate produces `~426` false alarms against only `74` frauds (~6:1 noise-to-signal). Therefore **PR-AUC, Recall, Precision, and F1** are the primary decision metrics.
3. **Resampling tradeoff in practice**: Training Paper B's stacking ensemble **raw** delivered the strongest baseline F1 (`0.8406`, Precision `0.9063`, only `6` FP), while `SMOTE-ENN` pushed recall higher (`0.8243`, catching `61/74` frauds vs `58/74` raw) with `91` FP.
4. **Classical vs. Deep Learning cost**: On tabular PCA data (`V1`–`V28`), Paper B's simple `RandomForest(100)` (`F1 = 0.8593`) and `MLP(64)` (`ROC-AUC = 0.9819`, `PR-AUC = 0.8464`, `0.031 MB`) actually outperformed the recurrent stacking ensembles while requiring far less training time — a crucial empirical lesson that sequence models do not automatically dominate well-scaled tabular features.

---

## 7. Improved Models, Optimal Fraud-Catching Thresholds & Rebuilt 3D Bank (`Part 1 + Merge`)
Keeping all 21 Paper A & Paper B baseline models completely untouched, we upgraded strictly from the **same two paper families** (`XGBoost`, `MLP`, `LSTM+GRU`) using `RepeatedStratifiedKFold(5×3)` on `train+val` (`242,085` rows, `418` frauds) with asymmetric banking cost (`missed fraud Amount + €5 × FP`) and `OOF Precision ≥ 0.90`.

### 7.1 Ablations (`5×3` OOF CV)
- **Feature test**: `30` raw features (`PR-AUC 0.86089`) beat `32` features `+log1p(Amount), +hour` (`0.85989`) → kept `30`.
- **Resampling ablation (XGBoost)**: **No Resampling (`€10,421`, PR `0.8595`)** > Class Weights (`€11,153`) > SMOTE-ENN (`€32,338`) > SMOTE (`€40,339`).

### 7.2 Deployed Winners, Best Thresholds & 95% Bootstrap CIs (Single Test Evaluation: 42,722 Rows, 74 Frauds)
| Model | Best Cut (Min Cost) | Max-F1 Cut | ROC-AUC [95% CI] | PR-AUC [95% CI] | Precision [95% CI] | Recall [95% CI] | F1 [95% CI] | TP / FP / FN | Test Cost (€) [95% CI] |
|---|---:|---:|---|---|---|---|---|---|---|
| **Model A · XGBoost Tuned** | **`0.254`** | `0.242` | `0.975 [0.953, 0.992]` | `0.846 [0.762, 0.920]` | `0.896 [0.827, 0.958]` | **`0.811 [0.716, 0.892]`** | `0.851 [0.785, 0.907]` | `60 / 7 / 14` | **`€4,302 [€1,470, €7,908]`** |
| **Model B · MLP Neural** | **`0.514`** | `0.430` | `0.975 [0.944, 0.994]` | `0.850 [0.769, 0.920]` | `0.879 [0.809, 0.948]` | `0.784 [0.689, 0.865]` | `0.829 [0.759, 0.886]` | `58 / 8 / 16` | `€4,572 [€1,652, €8,182]` |
| **Model C · Chief Soft-Vote** | **`0.473`** | `0.561` | `0.975 [0.952, 0.992]` | **`0.852 [0.773, 0.922]`** | **`0.935 [0.879, 0.984]`** | `0.784 [0.689, 0.865]` | **`0.853 [0.784, 0.908]`** | **`58 / 4 / 16`** | `€4,523 [€1,597, €8,147]` |
| Baseline A · RF (SMOTE) | `0.500` | — | `0.946 [0.909, 0.979]` | `0.729 [0.622, 0.818]` | `0.212 [0.185, 0.240]` | `0.838 [0.743, 0.919]` | `0.339 [0.298, 0.378]` | `62 / 230 / 12` | `€5,626 [€2,699, €9,274]` |
| Baseline B · Ens (SMOTE-ENN) | `0.500` | — | `0.940 [0.889, 0.980]` | `0.712 [0.596, 0.828]` | `0.401 [0.348, 0.460]` | `0.824 [0.730, 0.905]` | `0.540 [0.481, 0.602]` | `61 / 91 / 13` | `€4,703 [€1,891, €8,279]` |

- **Isotonic Calibration**: Improved OOF Brier slightly (`0.000406→0.000387`, `0.000439→0.000417`, `0.000442→0.000402`), but slightly worsened Test Brier (`0.000411→0.000426`, `0.000451→0.000475`, `0.000435→0.000455`), so raw probabilities are deployed.
- **120-Row JS Parity (`node parity_test.js`, `0.493 MB` bundle)**: `model_a 5.59e-7`, `model_b 4.98e-7`, `lstm_gru 5.98e-7`, `model_c 5.04e-7`, `base_a 4.94e-7`, `base_b 2.16e-6` — **120/120 PASS** (`< 1e-4`).
- **Rebuilt Banque Européenne 3D (`frontend/`)**: Collaborative rainy night street + stopping cars + baked-lightmap marble lobby + animated Rocketbox characters, wired directly to the improved models with dual brass domed gauges (`25%` / `51%` cuts), automated Manager Review (`mean ≥ mean cut` + Chief Model C), 3D Results Vault (`230 → 7 → 4` false alarms), `Hard case` test pool (`hard_cases.json`), counterfactual *"Why was it stopped?"*, top-5 z-score deviations, and Full Comparison modal.
- **Honest Limits**: Only **74 test frauds** (`±1.35%` recall per fraud, wide EUR cost CIs); random stratified split does not evaluate future temporal drift.
5. **Deployment engineering (great viva story)**: Public PyTorch/sklearn model artifacts live on **Hugging Face Model Hub** (`ccfd-paper-a`, `ccfd-paper-b`). Because HF gates `cpu-basic` Gradio Spaces behind PRO (`402 Payment Required`), exporting exact weights (`162 KB`) to a verified JavaScript engine (`< 5.4e-07` error vs Python) enables **$0 forever, 24/7, zero-cold-start** live inference inside both a **standalone Hugging Face Static Space** and **Vercel Serverless Functions**.

---

## 7. References (IEEE Style)
1. Jemai et al., "Credit Card Fraud Detection Using Machine Learning and Resampling Techniques," *IEEE Access*, 2024. *(Note: verify exact authors/volume/DOI from your assigned course PDF before final submission.)*
2. I. D. Mienye and Y. Sun, "A Deep Learning Ensemble With Data Resampling for Credit Card Fraud Detection," *IEEE Access*, vol. 11, pp. 30628–30638, 2023. *(Verify exact DOI/pages from your assigned course PDF.)*
3. Machine Learning Group — Université Libre de Bruxelles (ULB), "Credit Card Fraud Detection Dataset," Kaggle, `mlg-ulb/creditcardfraud`.
