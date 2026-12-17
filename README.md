# TailGuard

Official PyTorch implementation of *TailGuard: Progressive Reference Eligibility Determination for Long-Tailed Noisy Industrial Anomaly Detection*.

[Project Page and Online Supplement](https://modvance.github.io/TailGuard/) · [Supplementary Docs](docs/supplementary/README.md)

Industrial anomaly detection often faces severe class imbalance together with unlabeled defects in the training set. Under these conditions, a rare appearance may correspond either to a normal sample from a rare class or to a defect in a common class. TailGuard separates training retention, memory construction, and reference access during inference without requiring class, frequency, or contamination labels.

![TailGuard pipeline](assets/pipeline.png)

## Method overview

TailGuard builds on a frozen DINOv2 ViT-B/14 encoder with register tokens and a Dinomaly reconstruction decoder through three stages:

1. **Dynamic Head Purification**, or DHP, monitors early reconstruction errors normalized within visually similar head groups and removes likely contaminants while keeping all initial tail candidates intact.
2. **Tail Reconciliation and Preservation**, or TRP, compares each protected tail candidate against the purified head groups and reassigns head outliers before building patch references.
3. **Conditional Tail Enhancement**, or CTE, builds patch memories exclusively for tail groups and activates them only when a test query routes to a matching tail prototype, preventing defective tail patches from suppressing head anomaly scores.

Complete formulations, fixed selection criteria, and hyperparameters are documented in [docs/supplementary/method_details.md](docs/supplementary/method_details.md) and defined in [tailguard/config.py](tailguard/config.py).

## Main results

Mean performance in percent across all six settings on MVTec AD and VisA under Pareto, Step-K4, and Step-K1 distributions, with five independent splits per setting and 30 runs in total:

| Method | Backbone | I-AUROC | P-AUROC | P-AUPRO |
|---|---|---:|---:|---:|
| Dinomaly | DINOv2-Reg at 392 | 89.63 | 96.46 | 88.83 |
| TailedCore reproduced | WideResNet-50 at 224 | 92.23 | 95.44 | 85.29 |
| TailedCore with DINOv2-Reg | DINOv2-Reg at 392 | 92.93 | 95.61 | 89.15 |
| **TailGuard** | **DINOv2-Reg at 392** | **93.23** | **96.55** | **90.11** |

Across the complete test sets of Table 1 baselines, TailGuard also achieves 52.17% pixel AP compared with 50.99% for reproduced TailedCore and 49.78% for Dinomaly. Complete benchmark tables, head and tail component ablations, sensitivity studies, and mechanism analyses are provided in the [online supplementary material](docs/supplementary/README.md).

## Repository structure

```text
TailGuard
├── assets/                     # Pipeline illustration
├── docs/supplementary/         # Supplementary details, results, and summary tables
├── main.py                     # Training and evaluation entry point
├── build_datasets.sh           # Benchmark split construction script
├── manifests/                  # Official benchmark construction manifests
├── tailguard/
│   ├── config.py               # Default configuration and model variants
│   ├── data/                   # Dataset loaders, profiles, and manifest utilities
│   ├── engine/                 # Training pipeline and evaluation logic
│   ├── method/                 # TailSampler, DHP, TRP, CTE, and score fusion
│   ├── models/                 # Encoder, decoder, and reconstruction network
│   ├── optimizers/             # StableAdamW optimizer
│   ├── reporting/              # Metrics and diagnostic summaries
│   └── vendor/dinov2/          # DINOv2 ViT backbone definitions
├── tools/                      # Dataset conversion and split builders
└── requirements.txt
```

Datasets, pretrained checkpoints, and run outputs are excluded from version control. The pretrained DINOv2 checkpoint downloads automatically on first run.

## Environment

```bash
conda create -n tailguard python=3.8.12
conda activate tailguard
pip install -r requirements.txt
```

All paper experiments used PyTorch 1.12.0 and CUDA 11.3 on NVIDIA RTX 3090 GPUs. Run the commands below from the repository root.

## Data preparation

### MVTec AD

Download [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) and extract it to `../mvtec_anomaly_detection`, then build all benchmark splits using the supplied manifests:

```bash
bash build_datasets.sh \
  ../mvtec_anomaly_detection \
  ../tailguard_datasets \
  mvtecad-nlt
```

This creates five splits for each of `pareto`, `step_k4`, and `step_k1`. To construct a single split such as `step_k1` `seed01`:

```bash
bash build_datasets.sh \
  ../mvtec_anomaly_detection \
  ../tailguard_datasets \
  mvtecad-nlt step_k1 seed01
```

### VisA

Download [VisA](https://github.com/amazon-science/spot-diff), extract it to `../visa`, and convert it to the MVTec AD directory format:

```bash
python tools/convert_visa_to_mvtec_format.py \
  --source_dir ../visa \
  --target_dir ../visa_pytorch/1cls
```

Then construct the VisA splits:

```bash
bash build_datasets.sh \
  ../visa_pytorch/1cls \
  ../tailguard_datasets \
  visa-nlt
```

Append `step_k1 seed01` or any setting and seed name to build a single split.

## Training and evaluation

### MVTec AD

```bash
python main.py \
  --dataset_profile mvtec \
  --data_path ../tailguard_datasets/mvtecad-step_k4-seed01 \
  --save_name mvtecad-step_k4-seed01 \
  --gpu 0
```

### VisA

```bash
python main.py \
  --dataset_profile visa \
  --data_path ../tailguard_datasets/visa-step_k4-seed01 \
  --save_name visa-step_k4-seed01 \
  --gpu 0
```

Set `--data_path` to any constructed split directory and choose a unique `--save_name`. Use `--dataset_profile mvtec` for MVTec AD splits and `--dataset_profile visa` for VisA splits, where the setting is `pareto`, `step_k4`, or `step_k1` and the seed ranges from `seed01` to `seed05`.

Each run writes the trained weights, reference memories, product metrics, and run summary to `saved_results/<save_name>/`.

## Citation

Citation details will be added upon publication.

## Acknowledgments

This implementation builds on [Dinomaly](https://github.com/guojiajeremy/Dinomaly) and uses vision transformer definitions from [DINOv2](https://github.com/facebookresearch/dinov2).
