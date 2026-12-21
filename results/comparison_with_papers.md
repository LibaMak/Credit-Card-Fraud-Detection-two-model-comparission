# Comparison with Published IEEE Access Results

Evaluated on the same untouched stratified 15% test set (`42,722` rows, `74` fraud = `0.1732%`) at threshold `0.5`.
Paper B training configuration: `fast_mode=False`, `n_folds=10`, `epochs=10`, `torch=2.14.1+cu126`, `device=cuda`.

## 1. Paper A — Jemai et al. (*IEEE Access*, 2024)
Paper A provides no numeric summary table; qualitatively it reports **XGBoost best**, **Naive Bayes worst** (best NB accuracy `0.86` with SMOTE), **SMOTE best strategy**, and **random undersampling worst strategy**.

| Model | Strategy | Test Acc | Test Prec | Test Rec | Test F1 | Test Spec | ROC-AUC | PR-AUC | CV Mean F1 | CV Mean ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GaussianNB | ROS | 0.9744 | 0.0542 | 0.8378 | 0.1018 | 0.9746 | 0.9546 | 0.0770 | 0.1054 | 0.9641 |
| GaussianNB | RUS | 0.9655 | 0.0406 | 0.8378 | 0.0775 | 0.9657 | 0.9534 | 0.0576 | 0.1069 | 0.9645 |
| GaussianNB | SMOTE | 0.9761 | 0.0579 | 0.8378 | 0.1083 | 0.9763 | 0.9530 | 0.0825 | 0.1121 | 0.9638 |
| RandomForest | ROS | 0.9861 | 0.0961 | 0.8378 | 0.1725 | 0.9863 | 0.9496 | 0.7190 | 0.1872 | 0.9690 |
| RandomForest | RUS | 0.9707 | 0.0469 | 0.8243 | 0.0888 | 0.9709 | 0.9470 | 0.3974 | 0.0827 | 0.9559 |
| RandomForest | SMOTE | 0.9943 | 0.2123 | 0.8378 | 0.3388 | 0.9946 | 0.9460 | 0.7286 | 0.2841 | 0.9804 |
| XGBoost | ROS | 0.9851 | 0.0929 | 0.8649 | 0.1678 | 0.9853 | 0.9446 | 0.6110 | 0.1687 | 0.9785 |
| XGBoost | RUS | 0.9680 | 0.0457 | 0.8784 | 0.0868 | 0.9682 | 0.9433 | 0.6391 | 0.0832 | 0.9770 |
| XGBoost | SMOTE | 0.9820 | 0.0759 | 0.8378 | 0.1392 | 0.9823 | 0.9418 | 0.6618 | 0.1626 | 0.9804 |

- **GaussianNB + SMOTE accuracy**: measured `0.9761` vs. reported `0.8600` (delta `+0.1161`).
- **Mean Test F1 by Paper A strategy**: ROS: 0.1473, RUS: 0.0844, SMOTE: 0.1954.

## 2. Paper B — Mienye & Sun (*IEEE Access*, 2023)
### 2.1 Without Resampling (Raw)
| Model | Our Sens | Paper Sens | Δ Sens | Our Spec | Paper Spec | Δ Spec | Our AUC | Paper AUC | Δ AUC | Test F1 | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ensemble | 0.7838 | 0.905 | -0.1212 | 0.9999 | 0.966 | +0.0339 | 0.9436 | 0.920 | +0.0236 | 0.8406 | 0.7575 |
| AdaBoost | 0.6622 | 0.775 | -0.1128 | 0.9997 | 0.930 | +0.0697 | 0.9554 | 0.810 | +0.1454 | 0.7206 | 0.6997 |
| RandomForest | 0.7838 | 0.802 | -0.0182 | 0.9999 | 0.931 | +0.0689 | 0.9308 | 0.820 | +0.1108 | 0.8593 | 0.8267 |
| MLP | 0.7432 | 0.729 | +0.0142 | 0.9999 | 0.910 | +0.0899 | 0.9819 | 0.770 | +0.2119 | 0.8333 | 0.8464 |
| LSTM | 0.7838 | 0.771 | +0.0128 | 0.9998 | 0.920 | +0.0798 | 0.9435 | 0.810 | +0.1335 | 0.8286 | 0.7550 |
| GRU | 0.7838 | 0.734 | +0.0498 | 0.9998 | 0.915 | +0.0848 | 0.9274 | 0.790 | +0.1374 | 0.8345 | 0.7746 |

### 2.2 With SMOTE-ENN
| Model | Our Sens | Paper Sens | Δ Sens | Our Spec | Paper Spec | Δ Spec | Our AUC | Paper AUC | Δ AUC | Test F1 | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Ensemble | 0.8243 | 1.000 | -0.1757 | 0.9979 | 0.997 | +0.0009 | 0.9398 | 1.000 | -0.0602 | 0.5398 | 0.7119 |
| AdaBoost | 0.8649 | 0.966 | -0.1011 | 0.9752 | 0.984 | -0.0088 | 0.9462 | 0.980 | -0.0338 | 0.1069 | 0.7581 |
| RandomForest | 0.8243 | 0.945 | -0.1207 | 0.9996 | 0.961 | +0.0386 | 0.9660 | 0.940 | +0.0260 | 0.8133 | 0.8011 |
| MLP | 0.8108 | 0.928 | -0.1172 | 0.9993 | 0.952 | +0.0473 | 0.9621 | 0.930 | +0.0321 | 0.7317 | 0.7203 |
| LSTM | 0.8378 | 0.940 | -0.1022 | 0.9950 | 0.971 | +0.0240 | 0.9355 | 0.940 | -0.0045 | 0.3563 | 0.7342 |
| GRU | 0.8243 | 0.952 | -0.1277 | 0.9959 | 0.960 | +0.0359 | 0.9377 | 0.950 | -0.0123 | 0.3948 | 0.7157 |

## 3. Why Our Numbers Differ from the Published Papers

### 3.1 Split Protocol & Possible Resampling Leakage in Paper B
- In this reproduction, we apply a strict **stratified 70/15/15 split** (`random_state=42`) and fit `StandardScaler` on training data only. **All** resampling (ROS, RUS, SMOTE, SMOTE-ENN) occurs strictly inside the training split (or strictly inside each CV training fold).
- Paper B reports **1.000 sensitivity, 0.997 specificity, and 1.000 ROC-AUC** for its SMOTE-ENN Ensemble. On the real-world imbalanced test set (`~0.173%` fraud), achieving zero false negatives and near-zero false positives simultaneously is strongly consistent with **resampling before splitting** (data leakage), where synthetic SMOTE neighbors generated from the full dataset end up in both train and test sets, making test evaluation artificially easy.
- When evaluated cleanly on an untouched test split, SMOTE-ENN typically boosts recall/sensitivity substantially relative to raw training, often at the cost of lower precision (more false positives).

### 3.2 Hyperparameters & Training Budget
- **Paper A** uses deliberately very shallow ensembles (`n_estimators=5, max_depth=3`, RF with `max_samples=0.2, max_features=0.3`). With only 5 trees of depth 3, decision boundaries are coarse and sensitive to which majority samples appear under random undersampling.
- **Paper B** in our Phase 1 verification run uses `FAST=False` (`10` folds, `10` epochs) with a PyTorch `hidden=64` single-layer LSTM/GRU treating the 30 tabular features as a `(30, 1)` sequence. Arbitrary ordering of PCA components `V1..V28` is not a true temporal sequence, so with few epochs on raw heavily-imbalanced data (0.173% positives), sigmoid BCE classifiers can under-predict the minority class at threshold `0.5` unless tuned or trained longer (`--full`: 10 folds × 10 epochs).

### 3.3 Why Accuracy Is Misleading Under Severe Class Imbalance
- In `creditcard.csv`, **99.827%** of transactions are legitimate. A trivial model that always predicts `0` (legitimate) achieves **99.83% accuracy** while catching **0% of fraud**.
- High specificity (`tn / (tn + fp)`) is similarly easy to achieve when `tn` is ~42,648 rows.
- For fraud detection, **PR-AUC**, **Recall (Sensitivity)**, **Precision**, and **F1** are far more informative than Accuracy or even ROC-AUC (a 1% false-positive rate still generates ~426 false alarms on 42,648 legitimate transactions, outnumbering the 74 actual frauds nearly 6-to-1).

### 3.4 Hardware & Framework Differences
- This machine has an **NVIDIA GeForce RTX 4050 Laptop GPU** (6 GB VRAM). PyTorch `2.14.1+cu126` runs with CUDA enabled (`cuda_available=True`), so LSTM/GRU training and GPU inference run on CUDA (with CPU latency also benchmarked on 1,000 test rows). XGBoost GPU timing is measured directly on CUDA; pure scikit-learn estimators remain CPU-only (`inference_ms_gpu=null`).
- Framework differences (PyTorch vs TensorFlow/Keras, scikit-learn `1.7.2`, XGBoost `3.2.0`, imbalanced-learn `0.14.2`) introduce minor numerical and default-parameter differences relative to older published experiments.
