# MemPrivacy-preserving

**Protecting Privacy Against Membership Inference Attacks in Self-supervised Multimodal Contrastive Learning**

This repository evaluates cross-modal knowledge distillation (KD) for lightweight image encoders. It measures zero-shot classification on ImageNet-1K, image–text retrieval on Flickr30k, and susceptibility to membership inference attacks (MIAs).

## Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Usage](#usage)
  - [Knowledge distillation](#knowledge-distillation)
  - [Membership inference](#membership-inference)
  - [Downstream tasks](#downstream-tasks)
- [Experiments](#experiments)
  - [Paired KD comparison](#paired-kd-comparison)
  - [RN101 low-FPR evaluation](#rn101-low-fpr-evaluation)
  - [Adaptive and inverted attacks](#adaptive-and-inverted-attacks)
- [Evaluation Metrics](#evaluation-metrics)
- [Reference Resources](#reference-resources)

## Overview

A lightweight student learns from a frozen CLIP teacher through representation alignment, self-supervised contrastive learning, and Kullback–Leibler (KL) divergence correction. At inference, the student encodes an image and ranks class prompts or captions using precomputed text embeddings.

We evaluate task performance and membership inference separately. Classification and retrieval depend on the ranking of candidates for a given query. Membership inference examines whether scores differ systematically between members and nonmembers.

## Installation

Run the commands from the repository root in a Bash shell. Create the training environment using [environments.yml](environments.yml).

```bash
conda env create -f environments.yml
conda activate MemPrivacy-preserving
```

Configure the dataset, checkpoint, and output paths in the launchers for your local installation. The evaluation drivers accept `MODEL_PYTHON` to select a Python interpreter. Use Python 3.11 or later for `hashlib.file_digest` and NumPy 2.x for `numpy.trapezoid`.

## Project Structure

| Path | Contents |
| --- | --- |
| [src/](src/), [training/](training/), [utils/](utils/) | Model code, training routines, and shared utilities |
| [experiments/](experiments/) | Attack launchers, downstream tasks, and experiment-specific outputs |
| [script/](script/) | Training and evaluation scripts |
| [mia_attacks_tools/](mia_attacks_tools/) | Membership inference models and data preparation |
| [Additional-experiments/](Additional-experiments/) | Baseline implementations and notebooks |
| [assets/](assets/) | Membership, distillation, classification, and retrieval metrics |
| [downstream_tasks/](downstream_tasks/) | Downstream task data files |
| [KD_using_KL_Divergence/](KD_using_KL_Divergence/) | KD with KL divergence correction |

## Quick Start

To evaluate a trained student, set `MODEL_DIR` to your checkpoint directory and `CLIP_MIA_DIR` to the absolute path of [mia_attacks_tools/](mia_attacks_tools/) in the [attack launcher](experiments/run_mia_attack.sh). Configure the data and output directories in the launcher and [main.py](mia_attacks_tools/main.py).

```bash
bash experiments/run_mia_attack.sh --model Efficientnet_b0_imagenet_kd.pt
```

The launcher saves attack checkpoints in `results/attack_results/` and metrics in `results/mia_results/` under the configured project root.

## Usage

### Knowledge distillation

Choose a [baseline](script/baseline/) or a student training script for an [RN101](script/RN101_KD/) or [ViT-B-16](script/ViT_B_16_KD/) teacher. See [script/methods/](script/methods/) for ICL, FD, and CRD.

```bash
# RN50 baseline
bash script/baseline/RN50_imagenet_baseline.sh

# EfficientNet-B0 student with an RN101 teacher
bash script/RN101_KD/efficientnet_b0_imagenet_kd.sh
```

Use the [experiment manager](script/utils/experiment_manager.py) to list runs in the local log directory.

```bash
python3 script/utils/experiment_manager.py --logs-dir logs list
```

### Membership inference

The attack pipeline uses CC3M training and validation samples, MS COCO 2017, Flickr8k sketch data, and ImageNet-Sketch embeddings. The cosine similarity attack (CSA) thresholds paired image–text similarity. The weakly supervised attack (WSA) uses a classifier trained on image and text features.

```bash
bash experiments/run_mia_attack.sh \
  --model Efficientnet_b0_imagenet_kd.pt \
  --hyper-lambda 0.46 \
  --batch-size 32 \
  --workers 2
```

### Downstream tasks

| Task | Dataset | Evaluation |
| --- | --- | --- |
| [Zero-shot classification](experiments/downstream_tasks/zero_shot_classification.py) | ImageNet-1K | Rank class prompts by image–text similarity. |
| [Image–text retrieval](experiments/downstream_tasks/zero_shot_image_text_retrieval.py) | Flickr30k | Rank captions for each image and images for each caption. |

Use the task templates with your local model and dataset loaders, metrics implementation, and YAML configuration. See the [retrieval configuration](experiments/downstream_tasks/configs/retrieval_config.yaml) for an example.

## Experiments

The experiments use local checkpoints and data. For feature extraction, configure the evaluation helper used by the [KD feature loader](script/kd_comparison/features.py) and the [RN101 driver](script/rn101_low_fpr/run.sh).

### Paired KD comparison

The [paired KD driver](script/kd_comparison/run.sh) compares six student objectives against a shared teacher reference. The encoders remain frozen. Membership refers to the images used to train the teacher and student projection heads.

| Method | Supervision or role |
| --- | --- |
| Teacher | Reference projection for each teacher group |
| Vanilla KD | Conventional distillation baseline |
| DMP-ref | Teacher predictions on a disjoint reference set |
| SELENA-OOF | Out-of-fold predictions from submodels trained without the target example |
| TinyCLIP-AM | Image–text affinity matching |
| PromptKD-KL | KL matching over shared text features |
| **Our Method** | Cross-modal distillation at the shared projection stage |

[config.py](script/kd_comparison/config.py) lists five ViT-B-16 and three RN101 student configurations. [stats_kd.py](script/kd_comparison/stats_kd.py) defines the shared seeds `17, 29, 43, 71, 101`.

```bash
bash script/kd_comparison/run.sh compute
bash script/kd_comparison/run.sh check
```

The `compute` stage prepares features, fits the projection heads, and aggregates results. The `check` stage recomputes summaries from saved outputs. Group averages are stored in `experiments/kd_comparison/tables/macro.csv`.

### RN101 low-FPR evaluation

The [RN101 evaluation](script/rn101_low_fpr/run.sh) compares RN101, EfficientNet-B0, MobileNetV3, and MobileViT-S on the same CC3M image–caption pairs. We use 50,000 training pairs as candidate members and 4,166 validation pairs as candidate nonmembers, with one caption per image. Split membership serves as a proxy for pretraining exposure.

Use `compute` with local CC3M shards, inventories, checkpoints, the evaluation helper, and CUDA. Use `scores` to calculate statistics from an existing score pool and image index.

```bash
bash script/rn101_low_fpr/run.sh compute
```

```bash
bash script/rn101_low_fpr/run.sh scores
```

The driver writes `summary.csv`, `empirical.csv`, and `calibrated.csv` to `experiments/rn101_low_fpr/data/`.

### Adaptive and inverted attacks

The [adaptive evaluation](script/adaptive_mia_audit/run.sh) compares three attack settings. The attacker can transfer an existing decision rule, recalibrate its threshold, or train a new attack on student outputs. The [inversion evaluation](script/inverted_mia_audit/run.sh) measures how changing the score direction affects membership predictions.

The adaptive driver uses paired projection heads and local Python attack modules. For inversion, prepare the score bundles and sample IDs and configure the reference paths in [settings.py](script/inverted_mia_audit/settings.py).

```bash
# Adaptive evaluation
export MODEL_PYTHON="$(command -v python3)"
bash script/adaptive_mia_audit/run.sh compute

# Recompute metrics from stored scores
bash script/adaptive_mia_audit/run.sh scores
bash script/inverted_mia_audit/run.sh scores

# Generate figures from the inversion results
bash script/inverted_mia_audit/run.sh plots
```

For CSV inputs, use `sample_id,y_true,score` and an optional `pred` column for binary decisions. Label members `1` and nonmembers `0`. When predictions are absent, specify the decision threshold used for the original scores.

Use disjoint calibration and test sets. Choose the score direction and threshold on the calibration set, then apply both unchanged to the test set. Complementing binary decisions gives `1 − MIAcc`. Reversing score order gives `1 − AUC` when ties receive half credit. Recompute the true positive rate after reversing scores.

## Evaluation Metrics

### Attack performance

| Metric | Definition |
| --- | --- |
| Membership inference accuracy (MIAcc) | Fraction of correctly classified members and nonmembers. |
| Balanced accuracy | Mean of the true positive and true negative rates. |
| Area under the ROC curve (AUC) | The receiver operating characteristic (ROC) curve summarizes detection across thresholds. AUC measures how often a member outranks a nonmember, counting ties as one half. |
| TPR at a fixed FPR cap | True positive rate (TPR) at the last attainable ROC point within the false positive rate (FPR) budget. |
| Precision and F1 | Precision measures the fraction of predicted members that are actual members. F1 is the harmonic mean of precision and recall. |

The RN101 protocol evaluates FPR caps of 0.01%, 0.1%, 1%, 5%, and 10%. For `P` members and `N` nonmembers, `TPR = TP / P` and `FPR = FP / N`. Keep tied scores together and report the true positive (TP) and false positive (FP) counts with both denominators.

With 4,166 nonmembers, the three lowest caps allow 0, 4, and 41 false positives, respectively. Observing zero false positives at the smallest cap does not establish a zero population FPR. Report empirical ROC results separately from estimates obtained with a threshold fixed on the calibration set.

### Task utility and distillation

- **Classification** — Top-1, Top-5, and Top-10 accuracy on ImageNet-1K.
- **Retrieval** — Recall@1, Recall@5, and Recall@10 in both directions on Flickr30k. Mean recall averages the six values.
- **Distillation** — KL divergence measures disagreement between predictions. Cosine similarity measures feature alignment. Temperature controls the concentration of the softmax distribution.

The [assets/](assets/) directory contains the [KD](assets/kd_defense_evaluate_metrics.py), [membership inference](assets/mia_evaluate_metrics.py), [classification](assets/zero_shot_classification_metrics.py), and [retrieval](assets/zero_shot_image_text_retrieval_metrics.py) metrics modules. Output formats vary by workflow and include Excel workbooks, CSV tables, and score arrays.

## Reference Resources

- **Knowledge distillation** — [CLIP-KD](https://github.com/winycg/CLIP-KD) · [Code guide](https://zread.ai/winycg/CLIP-KD)
- **Membership inference** — [CLIP-MIA](https://github.com/reds-lab/CLIP-MIA) · [Code guide](https://zread.ai/reds-lab/CLIP-MIA)

Use only data and models you are authorized to evaluate. Keep private samples, credentials, and per-image membership scores out of public commits.
