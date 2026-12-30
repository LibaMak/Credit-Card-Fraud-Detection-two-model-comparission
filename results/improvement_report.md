# Improvement Report — Part 1 (Banque Européenne 3D Upgrade)

- **Dev set (train+val)**: `242,085` rows, `418` frauds (`0.1727%`), total fraud amount `€51,644.61`
- **Test set (touched once at end)**: `42,722` rows, `74` frauds, total fraud amount `€8,483.36`
- **CV protocol**: `RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42)` (15 folds, OOF averaged across 3 repeats)
- **Cost formula**: `sum(Amount of missed frauds) + €5 × false positives`
- **Selection rule**: OOF precision `>= 0.90`, then lowest total cost; near-ties within `2%` prefer smaller exported model
- **LightGBM installed**: `True` | **Device**: `cuda` | **Elapsed**: `1025.1s`

## 1. Feature Engineering Test (`log1p(Amount)`, `hour`)
- 30 features (`Time, V1..V28, Amount`): OOF PR-AUC = **`0.86089`**
- 32 features (`+ log1p(Amount), + hour`): OOF PR-AUC = **`0.85989`** (`-0.00100`)
- **Decision**: `KEEP_EXTRA = False` (final feature count = `30`)

## 2. OOF CV Candidate Table (`5 × 3` RepeatedStratifiedKFold)
| Candidate | Cat. | ROC-AUC | PR-AUC | Max F1 | R@P≥0.90 | R@P≥0.95 | P≥0.90? | Thr(Cost) | Cost@P90 (€) | P | R | Unconstr. Cost (€) | Est MB |
|---|---|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| `XGB_Ablation_NoResamp *(CV)*` | classical | 0.9835 | 0.8595 | 0.8679 | 0.8278 | 0.7632 | YES | 0.2540 | €10,421.00 | 0.917 | — | €9,485.00 | 0.127 |
| `XGB_Tuned_Top1` | classical | 0.9835 | 0.8595 | 0.8679 | 0.8278 | 0.7632 | YES | 0.2543 | €10,421.26 | 0.917 | 0.823 | €9,484.87 | 0.127 |
| `XGB_Tuned_Top2` | classical | 0.9836 | 0.8630 | 0.8643 | 0.8254 | 0.7727 | YES | 0.2100 | €10,429.69 | 0.910 | 0.823 | €10,168.97 | 0.175 |
| `XGB_Tuned_Top3 *(CV)*` | classical | 0.9831 | 0.8464 | 0.8590 | 0.8110 | 0.7536 | YES | 0.2230 | €10,722.00 | 0.902 | — | €10,453.00 | 0.226 |
| `Chief_SoftVote` | ensemble | 0.9857 | 0.8600 | 0.8583 | 0.7967 | 0.7823 | YES | 0.4725 | €10,790.76 | 0.917 | 0.792 | €10,217.18 | 0.346 |
| `MLP_Raw` | neural | 0.9775 | 0.8522 | 0.8539 | 0.7919 | 0.7057 | YES | 0.5138 | €10,824.49 | 0.906 | 0.787 | €10,010.18 | 0.063 |
| `XGB_Ablation_ClassWeight *(CV)*` | classical | 0.9519 | 0.8310 | 0.8604 | 0.8086 | 0.6053 | YES | 0.5500 | €11,153.00 | 0.926 | — | €10,593.00 | 0.075 |
| `Ref_PaperB_RF_Raw *(CV)*` | reference | 0.9586 | 0.8488 | 0.8678 | 0.8158 | 0.7943 | YES | 0.4630 | €11,185.00 | 0.951 | — | €10,400.00 | 0.791 |
| `MLP_SMOTE *(CV)*` | neural | 0.9411 | 0.8280 | 0.8479 | 0.7895 | 0.7368 | YES | 0.8400 | €13,078.00 | 0.904 | — | €10,009.00 | 0.063 |
| `RF_300_BalancedSub *(CV)*` | classical | 0.9806 | 0.8423 | 0.8459 | 0.7895 | 0.6483 | YES | 0.5900 | €14,262.00 | 0.909 | — | €10,686.00 | 1.994 |
| `LGBM_Raw *(CV)*` | optional_nonpaper | 0.9490 | 0.7934 | 0.8056 | 0.6890 | 0.5933 | YES | 0.9340 | €18,272.00 | 0.900 | — | €11,252.00 | 0.005 |
| `XGB_Ablation_SMOTEENN *(CV)*` | classical | 0.9700 | 0.7318 | 0.7551 | 0.3301 | 0.0120 | YES | 0.6300 | €32,338.00 | 0.902 | — | €10,894.00 | 0.148 |
| `XGB_Ablation_SMOTE *(CV)*` | classical | 0.9680 | 0.7132 | 0.7263 | 0.2010 | 0.1005 | YES | 0.9050 | €40,339.00 | 0.913 | — | €11,471.00 | 0.373 |
| `Neural_LSTM_GRU_Weighted` | neural | 0.9394 | 0.6914 | 0.8113 | 0.0024 | 0.0024 | YES | 0.7819 | €51,643.85 | 1.000 | 0.002 | €10,831.10 | 0.155 |
| `LGBM_ClassWeight *(CV)*` | optional_nonpaper | 0.9636 | 0.7139 | 0.7920 | 0.0000 | 0.0000 | NO | 0.6670 | €11,595.00 | 0.687 | — | €11,595.00 | 0.005 |

## 3. Selected Winners (Export Budget Check)
- **(A) Classical**: `XGB_Tuned_Top1` (`thr_min_cost=0.2543`, `thr_max_f1=0.2418`, est `0.177 MB`)
- **(B) Neural**: `MLP_Raw` (`thr_min_cost=0.5138`, `thr_max_f1=0.4296`, est `0.063 MB`)
- **(C) Chief (Soft-Vote)**: `['XGB_Tuned_Top1', 'MLP_Raw', 'Neural_LSTM_GRU_Weighted']` (`thr_min_cost=0.4725`, `thr_max_f1=0.5610`, est `0.396 MB`)
- **Total unique exported weights (est)**: **`0.396 MB`** (target `< 5.0 MB`)

## 4. Single Test Evaluation (`X_test`: 42,722 rows, 74 frauds) & Baseline Comparison
| Role | Model | Mode | Thr | ROC-AUC | PR-AUC | Prec | Rec | F1 | TP | FP | FN | Cost (€) | Brier |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_Classical | `XGB_Tuned_Top1` | tuned_min_cost_raw | 0.2543 | 0.9746 | 0.8458 | 0.8955 | 0.8108 | 0.8511 | 60 | 7 | 14 | €4,301.88 | 0.00041 |
| A_Classical | `XGB_Tuned_Top1` | tuned_max_f1_raw | 0.2418 | 0.9746 | 0.8458 | 0.8824 | 0.8108 | 0.8451 | 60 | 8 | 14 | €4,306.88 | 0.00041 |
| A_Classical | `XGB_Tuned_Top1` | default_0.5_raw | 0.5000 | 0.9746 | 0.8458 | 0.9500 | 0.7703 | 0.8507 | 57 | 3 | 17 | €4,534.20 | 0.00041 |
| A_Classical | `XGB_Tuned_Top1` | tuned_min_cost_isotonic | 0.2025 | 0.9683 | 0.8392 | 0.8824 | 0.8108 | 0.8451 | 60 | 8 | 14 | €4,306.88 | 0.00043 |
| B_Neural | `MLP_Raw` | tuned_min_cost_raw | 0.5138 | 0.9747 | 0.8504 | 0.8788 | 0.7838 | 0.8286 | 58 | 8 | 16 | €4,572.21 | 0.00045 |
| B_Neural | `MLP_Raw` | tuned_max_f1_raw | 0.4296 | 0.9747 | 0.8504 | 0.8676 | 0.7973 | 0.8310 | 59 | 9 | 15 | €4,552.31 | 0.00045 |
| B_Neural | `MLP_Raw` | default_0.5_raw | 0.5000 | 0.9747 | 0.8504 | 0.8788 | 0.7838 | 0.8286 | 58 | 8 | 16 | €4,572.21 | 0.00045 |
| B_Neural | `MLP_Raw` | tuned_min_cost_isotonic | 0.5525 | 0.9751 | 0.8327 | 0.8923 | 0.7838 | 0.8345 | 58 | 7 | 16 | €4,567.21 | 0.00048 |
| C_Chief_Ensemble | `Chief_SoftVote` | tuned_min_cost_raw | 0.4725 | 0.9747 | 0.8516 | 0.9355 | 0.7838 | 0.8529 | 58 | 4 | 16 | €4,522.91 | 0.00043 |
| C_Chief_Ensemble | `Chief_SoftVote` | tuned_max_f1_raw | 0.5610 | 0.9747 | 0.8516 | 0.9333 | 0.7568 | 0.8358 | 56 | 4 | 18 | €4,872.41 | 0.00043 |
| C_Chief_Ensemble | `Chief_SoftVote` | default_0.5_raw | 0.5000 | 0.9747 | 0.8516 | 0.9355 | 0.7838 | 0.8529 | 58 | 4 | 16 | €4,522.91 | 0.00043 |
| C_Chief_Ensemble | `Chief_SoftVote` | tuned_min_cost_isotonic | 0.2825 | 0.9714 | 0.8389 | 0.9333 | 0.7568 | 0.8358 | 56 | 4 | 18 | €4,872.41 | 0.00046 |
| Baseline_Ref | `Baseline_PaperA_RF_SMOTE` | baseline_0.5 | 0.5000 | 0.9460 | 0.7286 | 0.2123 | 0.8378 | 0.3388 | 62 | 230 | 12 | €5,626.01 | 0.01756 |
| Baseline_Ref | `Baseline_PaperB_Ensemble_SMOTEENN` | baseline_0.5 | 0.5000 | 0.9398 | 0.7119 | 0.4013 | 0.8243 | 0.5398 | 61 | 91 | 13 | €4,703.47 | 0.00228 |
| Baseline_Ref | `Baseline_PaperB_Ensemble_Raw` | baseline_0.5 | 0.5000 | 0.9436 | 0.7575 | 0.9062 | 0.7838 | 0.8406 | 58 | 6 | 16 | €4,827.21 | 0.00049 |
| Baseline_Ref | `Baseline_PaperB_RF_Raw` | baseline_0.5 | 0.5000 | 0.9308 | 0.8267 | 0.9508 | 0.7838 | 0.8593 | 58 | 3 | 16 | €4,494.01 | 0.00043 |

## 5. Isotonic Calibration (Brier Score Before → After)
| Role | Model | OOF Brier Before | OOF Brier After | Test Brier Before | Test Brier After |
|---|---|---:|---:|---:|---:|
| A_Classical | `XGB_Tuned_Top1` | 0.000406 | 0.000387 | 0.000411 | 0.000426 |
| B_Neural | `MLP_Raw` | 0.000439 | 0.000417 | 0.000451 | 0.000475 |
| C_Chief_Ensemble | `Chief_SoftVote` | 0.000442 | 0.000402 | 0.000435 | 0.000455 |

## 6. 95% Stratified Bootstrap Confidence Intervals (1,000 resamples on Test Set)
| Model | Thr | ROC-AUC [95% CI] | PR-AUC [95% CI] | Precision [95% CI] | Recall [95% CI] | F1 [95% CI] | Cost (€) [95% CI] |
|---|---:|---|---|---|---|---|---|
| `A_Classical (XGB_Tuned_Top1)` | 0.254 | 0.975 [0.953, 0.992] | 0.846 [0.762, 0.920] | 0.896 [0.827, 0.958] | 0.811 [0.716, 0.892] | 0.851 [0.785, 0.907] | €4,302 [€1,470, €7,908] |
| `B_Neural (MLP_Raw)` | 0.514 | 0.975 [0.944, 0.994] | 0.850 [0.769, 0.920] | 0.879 [0.809, 0.948] | 0.784 [0.689, 0.865] | 0.829 [0.759, 0.886] | €4,572 [€1,652, €8,182] |
| `C_Chief_Ensemble (Chief_SoftVote)` | 0.473 | 0.975 [0.952, 0.992] | 0.852 [0.773, 0.922] | 0.935 [0.879, 0.984] | 0.784 [0.689, 0.865] | 0.853 [0.784, 0.908] | €4,523 [€1,597, €8,147] |
| `Baseline_PaperA_RF_SMOTE` | 0.500 | 0.946 [0.909, 0.979] | 0.729 [0.622, 0.818] | 0.212 [0.185, 0.240] | 0.838 [0.743, 0.919] | 0.339 [0.298, 0.378] | €5,626 [€2,699, €9,274] |
| `Baseline_PaperB_Ensemble_SMOTEENN` | 0.500 | 0.940 [0.889, 0.980] | 0.712 [0.596, 0.828] | 0.401 [0.348, 0.460] | 0.824 [0.730, 0.905] | 0.540 [0.481, 0.602] | €4,703 [€1,891, €8,279] |
| `Baseline_PaperB_Ensemble_Raw` | 0.500 | 0.944 [0.906, 0.976] | 0.757 [0.653, 0.856] | 0.906 [0.828, 0.968] | 0.784 [0.689, 0.865] | 0.841 [0.773, 0.898] | €4,827 [€1,845, €8,497] |
| `Baseline_PaperB_RF_Raw` | 0.500 | 0.931 [0.889, 0.965] | 0.827 [0.737, 0.910] | 0.951 [0.899, 1.000] | 0.784 [0.689, 0.878] | 0.859 [0.794, 0.913] | €4,494 [€1,597, €8,087] |

## 7. What Helped, What Did Not, & Honest Limitations
- **What helped**: Proper hyperparameter tuning with early stopping, class-weighting / raw probabilities over aggressive oversampling when enforcing `precision >= 0.90`, and cost-aware threshold selection.
- **Resampling ablation note**: Aggressive oversampling (`SMOTE` / `SMOTE-ENN`) shifts predicted priors upward and increases false positives at default threshold `0.5`, hurting total cost unless recalibrated/threshold-tuned. `SMOTEENN` used `SMOTE(sampling_strategy=0.25)` + `ENN(sampling_strategy='all', n_neighbors=3)` inside each training fold for tractable 15-fold runtime.
- **Honest limits**: The test split contains **only 74 fraud cases**, so each single fraud missed or caught shifts Recall by `1.35%` and high-value fraud transactions dominate EUR total cost (wide bootstrap CIs). Random stratified splitting does not test future temporal drift across days/months.
- **Status**: Stopped after CV candidate table and single test evaluation. No JS export, `metrics.json` edit, or Hub push has been performed yet.
