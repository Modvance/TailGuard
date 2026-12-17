# Extended Experimental Results

[Supplementary Home](README.md) · [Method Details](method_details.md) · [Mechanism Analyses](mechanism_analysis.md)

All metrics below are reported as percentages and differences in percentage points unless stated otherwise.

## 1. Complete Benchmark Comparison for Table 1

Mean results across all six benchmark settings, totaling 30 runs on the official TailedCore splits and defect injections. For pixel localization, `P-AUPRO` is integrated up to 0.30 FPR over 200 thresholds, and `Pixel AP` is evaluated over all pixels of the complete test set, including normal images. Official HVQ requires true product class labels during inference to select codebooks, so only its published AUROC values are listed.

| Method | Paper I-AUROC | Paper P-AUROC | Repro I-AUROC | Repro P-AUROC | P-AUPRO | Full Test Pixel AP |
|---|---:|---:|---:|---:|---:|---:|
| PaDiM | 76.14 | 89.23 | 76.55 | 88.57 | 70.61 | 26.14 |
| HVQ | 76.97 | 92.85 | - | - | - | - |
| WinCLIP | 82.93 | 77.74 | 82.92 | 77.74 | 56.46 | 11.79 |
| AnomalyCLIP | 86.77 | 93.30 | 86.76 | 93.29 | 84.05 | 27.92 |
| PatchCore | 81.83 | 85.67 | 81.64 | 85.85 | 74.63 | 43.35 |
| SoftPatch | 79.01 | 88.97 | 78.88 | 89.07 | 71.05 | 36.38 |
| Dinomaly | - | - | 89.63 | 96.46 | 88.83 | 49.78 |
| TailedCore | 92.40 | 95.85 | 92.23 | 95.44 | 85.29 | 50.99 |
| **TailGuard** | **93.23** | **96.55** | **93.23** | **96.55** | **90.11** | **52.17** |

TailGuard achieves the highest mean across all six settings on every metric. Against reproduced TailedCore, TailGuard improves overall `P-AUPRO` by **+4.82 points** with paired 95% bootstrap CI `[1.96, 8.12]`, `P-AUROC` by **+1.11 points** with CI `[0.08, 2.22]`, and full test set `Pixel AP` from `50.99%` to **`52.17%`**. Against Dinomaly on the same backbone, TailGuard gains **+3.60 points** in `I-AUROC` with CI `[2.38, 4.91]` and **+2.39 points** in `Pixel AP` with CI `[0.28, 4.54]`, with paired core `I-AUROC` gains of **+3.46 points** and MVTec AD Holm corrected $p \le 0.0039$.

### TailGuard Results by Setting

| Setting | I-AUROC | P-AUROC | P-AUPRO | Full Test Pixel AP |
|---|---:|---:|---:|---:|
| MVTec AD Pareto | 96.66 | 96.58 | 92.47 | 64.93 |
| MVTec AD Step-K4 | 96.22 | 96.61 | 91.21 | 61.42 |
| MVTec AD Step-K1 | 95.34 | 95.61 | 90.80 | 61.27 |
| VisA Pareto | 92.87 | 97.45 | 90.61 | 44.22 |
| VisA Step-K4 | 91.06 | 97.05 | 89.26 | 42.76 |
| VisA Step-K1 | 87.23 | 95.99 | 86.34 | 38.46 |
| **Mean across six settings** | **93.23** | **96.55** | **90.11** | **52.17** |

## 2. Comparison with a Common DINOv2-Reg Backbone

To isolate algorithmic gains from backbone strength, Dinomaly, TailedCore, and TailGuard were evaluated using the exact same frozen DINOv2-Reg ViT-B/14 encoder, 448 to 392 crop, and 30 matched training splits. For TailedCore, WideResNet-50 features were replaced by normalized DINOv2-Reg patch embeddings averaged across blocks 2 to 9 together with CLS tokens, while retaining its native scoring and smoothing pipeline.

| Method with DINOv2-Reg at 392 × 392 | I-AUROC | P-AUROC | P-AUPRO | Head P-AUPRO |
|---|---:|---:|---:|---:|
| Dinomaly | 89.63 | 96.46 | 88.83 | 89.48 |
| TailedCore with DINOv2-Reg | 92.93 | 95.61 | 89.15 | 88.63 |
| **TailGuard** | **93.23** | **96.55** | **90.11** | **92.46** |

Even with identical DINOv2-Reg features, TailGuard outperforms both baselines across all metrics. Tail compensation via shared memory in DINOv2-Reg TailedCore still degrades head localization to `88.63%` head P-AUPRO, below plain Dinomaly at `89.48%`, whereas TailGuard raises head P-AUPRO to **`92.46%`**, a gain of **+3.83 points** over DINOv2-Reg TailedCore.

## 3. Variability Across Splits

Table 1 in the paper follows the TailedCore convention in which standard deviations pool difficulty differences among products within each setting. Separating variability across the five independent splits per setting confirms stable behavior:

| Metric | MVTec Pareto | MVTec K4 | MVTec K1 | VisA Pareto | VisA K4 | VisA K1 | Mean ± SD |
|---|---:|---:|---:|---:|---:|---:|---:|
| I-AUROC | 96.66 ± 0.72 | 96.22 ± 0.42 | 95.34 ± 1.21 | 92.87 ± 0.63 | 91.06 ± 2.12 | 87.23 ± 4.81 | **93.23 ± 1.08** |
| P-AUROC | 96.58 ± 0.52 | 96.61 ± 0.61 | 95.61 ± 1.34 | 97.45 ± 0.90 | 97.05 ± 1.15 | 95.99 ± 1.27 | **96.55 ± 0.29** |
| P-AUPRO | 92.47 ± 0.44 | 91.21 ± 1.71 | 90.80 ± 1.61 | 90.61 ± 2.86 | 89.26 ± 3.00 | 86.34 ± 1.68 | **90.11 ± 0.63** |

Source: [`data/construction_variability.csv`](data/construction_variability.csv).

## 4. Head and Tail Results by Setting

Each cell reports `Tail / Head / All` scores across the 30 runs, with TailedCore values from the published benchmark:

### I-AUROC as Tail / Head / All

| Method | MVTec Pareto | MVTec K4 | MVTec K1 | VisA Pareto | VisA K4 | VisA K1 | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| TailedCore | 96.55 / 95.24 / 96.13 | 95.82 / 95.34 / 95.72 | 93.54 / 95.77 / 94.44 | 87.55 / 93.06 / 90.86 | 85.16 / 95.91 / 89.65 | 82.97 / 94.11 / 87.61 | 90.26 / 94.91 / 92.40 |
| **TailGuard** | **97.57** / **95.55** / **96.66** | **97.11** / 94.88 / **96.22** | **95.65** / 94.87 / **95.34** | **93.62** / 92.67 / **92.87** | **88.07** / 95.25 / **91.06** | 81.02 / **95.91** / 87.23 | **92.17** / 94.86 / **93.23** |

### P-AUROC as Tail / Head / All

| Method | MVTec Pareto | MVTec K4 | MVTec K1 | VisA Pareto | VisA K4 | VisA K1 | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| TailedCore | 96.08 / 95.01 / 95.30 | 95.56 / 93.20 / 94.75 | 94.19 / 93.70 / 94.00 | 97.98 / 97.25 / 97.49 | 96.80 / 97.02 / 96.90 | 96.12 / 97.39 / 96.65 | 96.12 / 95.60 / 95.85 |
| **TailGuard** | **97.76** / **95.08** / **96.58** | **96.17** / **97.27** / **96.61** | **94.42** / **97.40** / **95.61** | 97.96 / 97.20 / 97.45 | 95.77 / **98.83** / **97.05** | 94.05 / **98.69** / 95.99 | 96.02 / **97.41** / **96.55** |

Source: [`data/head_tail_results.csv`](data/head_tail_results.csv).

## 5. Component Ablations with Head and Tail Splits

Table 2 in the paper averages all six settings on matched training splits and reports `P-AUPRO` because `P-AUROC` saturates on large normal backgrounds. Below we report both `P-AUROC` and `P-AUPRO`, together with `I-AUROC`, `Pixel AP`, and full head and tail breakdowns:

| Variant | All I-AUROC | Head I-AUROC | Tail I-AUROC | All P-AUROC | Head P-AUROC | Tail P-AUROC |
|---|---:|---:|---:|---:|---:|---:|
| Reconstruction core | 90.44 | 87.95 | 92.80 | 96.53 | 96.82 | 96.48 |
| + DHP | 93.49 | 95.12 | 92.67 | 96.75 | 97.53 | 96.29 |
| + DHP + CTE without TRP | 94.51 | 95.17 | 94.27 | 95.93 | 96.09 | 96.03 |
| **TailGuard** | **94.53** | **95.18** | **94.31** | **96.89** | **97.53** | **96.47** |

| Variant | All P-AUPRO | Head P-AUPRO | Tail P-AUPRO | All Pixel AP | Head Pixel AP | Tail Pixel AP |
|---|---:|---:|---:|---:|---:|---:|
| Reconstruction core | 88.47 | 89.55 | 88.00 | 49.64 | 45.21 | 54.60 |
| + DHP | 89.89 | 92.81 | 87.99 | 52.27 | 50.87 | 54.75 |
| + DHP + CTE without TRP | 89.98 | 88.50 | 91.24 | 50.89 | 46.97 | 54.90 |
| **TailGuard** | **90.92** | **92.81** | **89.72** | **52.51** | **50.87** | **54.71** |

Each stage performs its intended role:
- **DHP** removes head contaminants and lifts head `I-AUROC` by **+7.17 points**, from `87.95%` to `95.12%`, and head `P-AUPRO` by **+3.26 points**, from `89.55%` to `92.81%`.
- **CTE without TRP** lifts tail `I-AUROC` from `92.67%` to `94.27%`, but feeding unverified tail candidates into localization memory drops head `P-AUPRO` by **4.31 points**, from `92.81%` to `88.50%`, and head `P-AUROC` by **1.44 points**, from `97.53%` to `96.09%`.
- **TRP** cuts candidate contamination from `8.56%` to `2.12%`, restoring head `P-AUPRO` to **`92.81%`** and raising overall `P-AUPRO` to **`90.92%`** and `P-AUROC` to **`96.89%`**.

### Ablation Results by Setting

| Variant as I-AUROC / P-AUPRO | MVTec Pareto | MVTec K4 | MVTec K1 | VisA Pareto | VisA K4 | VisA K1 | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reconstruction core | 93.32 / 90.08 | 89.08 / 88.86 | 88.08 / 86.07 | 91.71 / 92.31 | 90.84 / 90.21 | 89.01 / 84.04 | 90.34 / 88.60 |
| + DHP | 96.86 / 92.44 | 95.82 / 91.53 | 93.18 / 88.42 | 93.83 / 92.77 | 91.43 / 89.43 | 89.81 / 84.74 | 93.49 / 89.89 |
| + DHP + CTE without TRP | 96.96 / 89.84 | 95.86 / 88.70 | 96.39 / 89.56 | 93.70 / 92.39 | 91.89 / 90.13 | 92.26 / 89.26 | 94.51 / 89.98 |
| **TailGuard** | **97.08 / 92.32** | **95.86 / 92.05** | **96.36 / 90.63** | **93.72 / 92.69** | **91.97 / 90.21** | **92.21 / 87.62** | **94.53 / 90.92** |

Source: [`data/component_ablation.csv`](data/component_ablation.csv). Enabling TRP without CTE produces identical reconstruction predictions to DHP alone, with maximum absolute metric difference below $2 \times 10^{-7}$ across all six settings, confirming that TRP acts purely through the reference memory in CTE.

### Reference View Roles and Direct Head Protection Test

- **Reference views**: On the ablation across six settings, the coverage view reaches `94.51%` I-AUROC and `89.98%` P-AUPRO, the reconciled view reaches `94.16%` I-AUROC and `90.92%` P-AUPRO, and combining both reaches **`94.53%` I-AUROC and `90.92%` P-AUPRO**. Across all 30 runs, the coverage view protects image ranking at `93.35%` compared to `93.00%` for the reconciled view alone and `92.73%` for DHP reconstruction, while reconciled maps guard localization.
- **Direct leakage test comparing FSA and CTE**: Enabling shared memory FSA in TailedCore on MVTec Step-K4 and Step-K1 across 10 runs reduces head `I-AUROC` by **1.79** and **1.50 points** and head `P-AUROC` by **2.67** and **2.77 points**, hurting head classes in 9 of 10 runs. Across all 30 runs, CTE in TailGuard improves tail `I-AUROC` by **+1.04 points** on average, up to `+3.09` on MVTec K1 and `+2.23` on VisA K1, with zero head loss across 5 of 6 settings.

## 6. Sensitivity, Efficiency, and Route Threshold Calibration

### Hyperparameter Sensitivity

Varying one DHP parameter at a time on MVTec Step-K1 and VisA Step-K4, reported as `I-AUROC / P-AUPRO`:

| Configuration | MVTec Step-K1 | VisA Step-K4 |
|---|---:|---:|
| **Default with 10% cap, window 1,500, auto 6 groups** | **96.59 / 90.74** | **92.96 / 90.19** |
| Removal cap 5% | 94.74 / 89.87 | 92.38 / 89.88 |
| Removal cap 15% | 96.70 / 90.77 | 93.02 / 90.30 |
| Monitoring end 1,000 | 96.76 / 90.87 | 92.64 / 90.09 |
| Monitoring end 2,000 | 96.49 / 90.64 | 92.89 / 90.46 |
| Fixed $k = 6$ | 96.59 / 90.74 | 92.96 / 90.19 |
| Fixed $k = 12$ | 96.58 / 90.80 | 93.24 / 91.92 |
| Fixed $k = 20$ | 95.72 / 90.08 | 93.18 / 92.76 |

Across window lengths from `1,000` to `2,000`, group counts of `auto`, `6`, and `12`, and removal caps from `10%` to `15%`, `I-AUROC` varies by at most **0.31 points**.

### Overhead and Memory Footprint

- **Training rollback**: Restoring the early checkpoint and repeating optimization steps takes **81.3 s** for 160 steps on MVTec K1 and **20.9 s** for 40 steps on VisA K4, under **1.3%** of base reconstruction training time. Periodic DHP monitoring runs offline during early training and adds zero retraining cost during inference.
- **CTE memory footprint**: FP32 patch features across both views occupy **27.6 to 279.1 MiB** across the six settings, as listed in [`data/cte_storage.csv`](data/cte_storage.csv):

| Setting | Coverage / Reconciled Banks | Coverage / Reconciled Patches | Total Storage in MiB |
|---|---:|---:|---:|
| MVTec Pareto | 15 / 2 | 63,504 / 9,408 | 213.6 |
| MVTec K4 | 24 / 17 | 42,336 / 28,224 | 206.7 |
| MVTec K1 | 17 / 8 | 21,952 / 6,272 | 82.7 |
| VisA Pareto | 5 / 4 | 57,632 / 37,632 | 279.1 |
| VisA K4 | 9 / 5 | 21,168 / 12,544 | 98.8 |
| VisA K1 | 7 / 4 | 6,272 / 3,136 | 27.6 |

### Route Threshold Calibration at 5% FPR

For fixed threshold deployment without class or frequency labels, we calibrate a 5% FPR threshold via five fold cross validation using normal images across all 30 runs and 58,305 test observations, comparing a global threshold against separate thresholds fitted for each predicted head or tail route:

| Score and Thresholding | FPR | Head FPR | Tail FPR | Overall Recall | Head Recall | Tail Recall |
|---|---:|---:|---:|---:|---:|---:|
| Reconstruction global | 5.05 | 0.85 | 8.91 | 43.38 | 32.37 | 52.92 |
| TailGuard global | 5.11 | 0.41 | 9.43 | 31.57 | 3.86 | 55.59 |
| **TailGuard by route** | **5.15** | **3.20** | **6.93** | **54.23** | **57.92** | **51.03** |

Calibrating separate thresholds for each route resolves the scale difference between routes without class labels, raising overall recall from `43.38%` to **`54.23%`** and head recall from `32.37%` to **`57.92%`**. In the Step-K4 and Step-K1 settings, misrouting of defective head images to tail groups occurs rarely, between `0.80%` and `7.71%`, and those misrouted defects receive a **`+0.20`** average median raw anomaly score increase rather than score suppression.

## 7. Qualitative Example Pixel AP

Individual image pixel AP scores for the qualitative examples shown in the paper, computed from raw unnormalized anomaly maps in [`data/qualitative_pixel_ap.csv`](data/qualitative_pixel_ap.csv):

| Dataset in Step-K4 | Example | SoftPatch | TailedCore | **TailGuard** |
|---|---|---:|---:|---:|
| MVTec AD | Bottle | 10.10 | 65.04 | **95.92** |
| MVTec AD | Grid, bent | 1.79 | 47.18 | **49.38** |
| MVTec AD | Grid, thread | 1.43 | 50.45 | **52.43** |
| MVTec AD | Metal Nut | 13.82 | 79.62 | **95.30** |
| MVTec AD | Pill | 44.77 | 45.87 | **72.12** |
| MVTec AD | Tile | 73.11 | 70.87 | **96.85** |
| VisA | Capsules | - | 26.90 | **92.60** |
| VisA | Chewing Gum | - | 46.00 | **69.20** |
