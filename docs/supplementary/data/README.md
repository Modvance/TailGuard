# Summary Data Tables

[Supplementary Home](../README.md) · [Extended Results](../additional_results.md) · [Mechanism Analyses](../mechanism_analysis.md)

The CSV tables below contain the structured numerical results accompanying the supplementary material, with all scores and rates in percent unless noted otherwise:

| File | Description |
|---|---|
| [`head_tail_results.csv`](head_tail_results.csv) | TailedCore and TailGuard I-AUROC and P-AUROC broken down by tail, head, and all classes |
| [`construction_variability.csv`](construction_variability.csv) | Means and sample standard deviations across the five independent splits per setting |
| [`component_ablation.csv`](component_ablation.csv) | Component ablation results by setting for `I-AUROC` and `P-AUPRO` |
| [`joint_setting_contrast.csv`](joint_setting_contrast.csv) | Interaction contrast across four combinations of class balance and noise |
| [`tailsampler_audit.csv`](tailsampler_audit.csv) | TailSampler AUROC and AP for tail identification vs. contamination detection |
| [`dhp_early_evidence.csv`](dhp_early_evidence.csv) | Defect separability of raw, normalized within groups, and GMM posterior early reconstruction errors |
| [`dhp_equal_budget.csv`](dhp_equal_budget.csv) | Comparison between DHP and global early error filtering at equal removal budgets |
| [`trp_reference_quality.csv`](trp_reference_quality.csv) | Pooled reference purity, contamination rate, and clean tail coverage before and after TRP |
| [`cte_storage.csv`](cte_storage.csv) | Bank counts, patch counts, and FP32 memory footprint for CTE |
| [`qualitative_pixel_ap.csv`](qualitative_pixel_ap.csv) | Pixel AP of individual qualitative examples shown in the paper |
| [`protocol.json`](protocol.json) | Structured evaluation and aggregation metadata |
