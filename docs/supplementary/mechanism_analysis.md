# Mechanism and Reference Quality Analyses

[Supplementary Home](README.md) · [Method Details](method_details.md) · [Extended Results](additional_results.md)

This page documents the diagnostic analyses behind the three stages in TailGuard. All true frequency and defect injection labels are used strictly after training for auditing.

## 1. Joint Effect of Class Imbalance and Contamination

To quantify how class imbalance interacts with training contamination, we trained the same reconstruction core under four conditions combining balanced or imbalanced sampling with clean or contaminated data, and computed the interaction contrast:

$$
\Delta_Y = \left(Y_{\mathrm{LT,noise}} - Y_{\mathrm{LT,clean}}\right) - \left(Y_{\mathrm{bal,noise}} - Y_{\mathrm{bal,clean}}\right).
$$

Negative values indicate larger contamination degradation under imbalanced training, as stored in [`data/joint_setting_contrast.csv`](data/joint_setting_contrast.csv):

| Metric | Balanced Clean | Balanced Noisy | Imbalanced Clean | Imbalanced Noisy | Interaction $\Delta_Y$ | Negative Settings |
|---|---:|---:|---:|---:|---:|---:|
| I-AUROC | 99.17 | 96.74 | 96.04 | 90.35 | −3.25 | 6 / 6 |
| Image AP | 99.33 | 97.87 | 97.04 | 93.89 | −1.68 | 6 / 6 |
| Image F1 | 97.60 | 95.04 | 94.36 | 89.93 | −1.87 | 6 / 6 |
| P-AUROC | 98.55 | 98.12 | 97.58 | 96.53 | −0.63 | 6 / 6 |
| Pixel AP | 61.15 | 56.29 | 54.83 | 49.30 | −0.67 | 4 / 6 |
| Pixel F1 | 62.41 | 58.11 | 56.95 | 51.67 | −0.97 | 4 / 6 |
| P-AUPRO | 94.59 | 93.47 | 91.83 | 88.57 | −2.14 | 6 / 6 |

Contamination reduces mean `I-AUROC` by `2.43` points under balanced training and by `5.69` points under imbalanced training, yielding a contrast of `−3.25` points that is negative across all six settings.

## 2. TailSampler Audit for Frequency vs. Normality

We evaluate the same TailSampler rarity score, defined as the reciprocal estimated class size, on two distinct binary ranking tasks:
- **Task 1, Tail identification**: positive samples are genuine tail training images, and negative samples are all other training images.
- **Task 2, Contamination identification**: positive samples are injected defective training images, and negative samples are all clean training images.

Because the two tasks evaluate different binary targets with different positive prevalences, they show that TailSampler captures **sample frequency rather than normality**, as recorded in [`data/tailsampler_audit.csv`](data/tailsampler_audit.csv):

| Setting | Train Images | Tail / Noisy Positives | Tail AUROC | Tail AP | Contamination AUROC | Contamination AP |
|---|---:|---:|---:|---:|---:|---:|
| MVTec Pareto | 811 | 56 / 74 | 99.87 | 97.00 | 41.21 | 8.77 |
| MVTec K4 | 1,624 | 36 / 144 | 99.76 | 84.86 | 52.36 | 13.17 |
| MVTec K1 | 1,885 | 9 / 170 | 99.95 | 81.82 | 52.06 | 16.09 |
| VisA Pareto | 2,175 | 48 / 104 | 100.00 | 100.00 | 50.47 | 4.69 |
| VisA K4 | 4,290 | 28 / 202 | 95.22 | 76.47 | 50.20 | 5.06 |
| VisA K1 | 4,269 | 7 / 202 | 95.25 | 85.78 | 49.55 | 5.60 |
| **Mean on first splits** | **15,054** | **184 / 896** | **98.34** | **87.66** | **49.31** | **8.90** |
| **Mean on all 30 splits** | **68,747** | **938 / 4,133** | **95.55** | **83.52** | **48.66** | **8.13** |

Across both six splits at `98.34%` vs. `49.31%` and all 30 splits at `95.55%` vs. `48.66%`, TailSampler accurately locates rare tail classes while remaining near chance for separating injected defects.

## 3. Early Reconstruction Error Evidence

At the early checkpoint selected by DHP, ranking initial head candidates by error normalized within each group improves defect separability substantially over raw unnormalized errors, as recorded in [`data/dhp_early_evidence.csv`](data/dhp_early_evidence.csv):

| Setting | Selected Iter | Head Samples / Noisy | Raw Error AUROC / AP | Normalized AUROC / AP | GMM Posterior AUROC / AP |
|---|---:|---:|---:|---:|---:|
| MVTec Pareto | 980 | 730 / 69 | 98.62 / 95.25 | 97.69 / 93.04 | 97.40 / 85.49 |
| MVTec K4 | 1,140 | 1,570 / 126 | 91.16 / 68.20 | 96.22 / 81.04 | 94.58 / 79.92 |
| MVTec K1 | 1,140 | 1,857 / 151 | 99.05 / 92.62 | 98.74 / 89.19 | 98.78 / 86.84 |
| VisA Pareto | 200 | 2,022 / 99 | 79.66 / 12.79 | 91.78 / 34.95 | 87.30 / 32.80 |
| VisA K4 | 1,500 | 4,263 / 199 | 94.02 / 70.76 | 97.57 / 73.28 | 96.83 / 70.35 |
| VisA K1 | 1,360 | 4,261 / 200 | 93.54 / 70.20 | 97.53 / 73.88 | 97.28 / 72.07 |
| **Mean / total** | - | **14,703 / 844** | **92.68 / 68.30** | **96.59 / 74.23** | **95.36 / 71.24** |

## 4. Equal Budget Sample Removal: DHP vs. Global Filtering

Comparing DHP against a global filter that removes the exact same count of top error images at the same early checkpoint, backed by [`data/dhp_equal_budget.csv`](data/dhp_equal_budget.csv):

| Evaluation Scope | Strategy | Removed | Precision | Contamination Recall | Clean Head Retained | Clean Tail Retained |
|---|---|---:|---:|---:|---:|---:|
| First six splits | Global filter | 1,364 | 50.81 | 65.44 | 96.71 | 11.47 |
| First six splits | **DHP** | **1,364** | **59.80** | **77.77** | **96.11** | **95.24** |
| All 30 splits | Global filter | 6,011 | 49.47 | 62.25 | 96.91 | 13.75 |
| All 30 splits | **DHP** | **6,011** | **61.69** | **76.11** | **96.49** | **93.70** |

At equal removal budgets across all 30 runs, global error filtering discards **86.25%** of clean tail samples, including 100% on Step-K1, whereas DHP retains **93.70%** of clean tail samples and **96.49%** of clean head samples while improving contamination recall by **+13.86 points**.

![Equal budget purification and TRP reference quality with 95% bootstrap intervals across 30 splits](reference_intervals.png)

## 5. Reference Purity and Coverage After TRP

Pooled across all 30 splits in [`data/trp_reference_quality.csv`](data/trp_reference_quality.csv), TRP reduces reference contamination by more than fourfold and excludes 85.09% of defective candidates:

| Pooled Reference Metric | Initial Candidates $\mathcal{T}_0$ | Reconciled References $\mathcal{T}^*$ |
|---|---:|---:|
| Reference purity with 95% CI | 91.44% `[89.01, 93.73]` | **97.88%** `[97.12, 98.94]` |
| Contamination rate | 8.56% | **2.12%** |
| Contaminant retention | 100.00% | **14.91%** |
| Clean tail coverage with 95% CI | 94.67% `[91.07, 97.87]` | 66.10% `[53.08, 77.97]` |

Because CTE pairs the broad coverage view $\mathcal{T}_0$ for image scoring with the purified reconciled view $\mathcal{T}^*$ for pixel localization, TailGuard maintains both strong image recall and clean head localization.
