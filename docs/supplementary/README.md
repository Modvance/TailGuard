# TailGuard Supplementary Material

[Repository README](../../README.md) · [Summary CSV Data](data/README.md)

This directory provides implementation details, extended experimental results, and mechanism analyses accompanying the ICASSP paper *TailGuard: Progressive Reference Eligibility Determination for Long-Tailed Noisy Industrial Anomaly Detection*.

## Contents

| Document | Description |
|---|---|
| [Method and Implementation Details](method_details.md) | Problem setup, exact DHP, TRP, and CTE formulations, fixed thresholds, and full hyperparameter table |
| [Extended Experimental Results](additional_results.md) | Complete Table 1 pixel metrics, common backbone comparison, split variability, head and tail ablations, FSA vs. CTE, sensitivity, storage, and route calibration |
| [Mechanism and Reference Analyses](mechanism_analysis.md) | Joint imbalance and noise contrast, TailSampler frequency audit, early reconstruction errors, equal budget purification, and TRP reference purity and coverage |
| [Summary Data Tables](data/README.md) | Structured CSV files backing the supplementary tables |

## Evaluation Protocol

Experiments follow the official benchmark protocol from TailedCore across MVTec AD with 15 classes and VisA with 12 classes under three frequency regimes: **Pareto**, **Step-K4** with four normal training images per tail class, and **Step-K1** with one normal training image per tail class. Each of the six settings uses five independent data constructions, giving 30 runs in total from the exact manifests in [`manifests/`](../../manifests/).

- **Metrics**: Image `I-AUROC`, pixel `P-AUROC`, region overlap `P-AUPRO` integrated up to 0.30 FPR over 200 thresholds, and full test set pixel Average Precision, or `Pixel AP`.
- **Aggregation**: Metrics are computed per product, averaged across products within each construction, averaged across the five constructions per setting, and averaged equally across the six settings.
- **Unsupervised operation**: True class identities, head and tail memberships, and injected defect indicators are never used during training, reference selection, or inference. They are used only after evaluation for diagnostic analysis.

## Run Outputs

Each run executed via [`main.py`](../../main.py) saves `final_model.pt` in `saved_results/<save_name>/` together with structured summaries in `saved_results/<save_name>/tailguard/`:

| File | Description |
|---|---|
| `train_audit.csv` | Candidate memberships, DHP pruning decisions, and TRP assignments |
| `training_dynamics.csv` | Early group reconstruction statistics and rollback checkpoint selection |
| `test_scores.csv` | Coverage, reconciled, and fused inference image scores |
| `per_class_metrics.csv` | Image and pixel evaluation metrics for each product |
| `run_summary.json` | Configuration, timing summary, and aggregate scores |
| `coverage_memory.pt` and `reconciled_memory.pt` | Serialized tail patch memories for both views |
