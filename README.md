# MemPrivacy-preserving

**Protecting Privacy Against Membership Inference Attacks in Self-supervised Multimodal Contrastive Learning**

This repository studies how cross-modal knowledge distillation (KD) affects zero-shot performance and membership inference in lightweight image encoders. It includes training scripts, membership inference attacks (MIAs), and evaluation tools for ImageNet-1K classification and Flickr30k image–text retrieval.

[Run the CPU smoke test](#quick-start) to check detection at low false positive rates (FPRs) without downloading images or loading checkpoints. See [Additional experiments](#additional-experiments) for the paper workflows.

## Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Additional experiments](#additional-experiments)
  - [Paired KD and Table II refit](#paired-kd-and-table-ii-refit)
  - [RN101 low-FPR protocol](#rn101-low-fpr-protocol)
  - [Adaptive and inverted evaluation](#adaptive-and-inverted-evaluation)
  - [Standalone inversion check](#standalone-inversion-check)
- [Evaluation Metrics](#evaluation-metrics)
- [Reference Resources](#reference-resources)

## Overview

A lightweight student learns from a CLIP teacher through representation alignment, contrastive learning, and KL divergence correction. At inference, the student compares its image embedding with precomputed text embeddings. We evaluate whether it ranks the correct class or caption highly and whether an attacker can infer training membership from its outputs.

The experiments use two definitions of membership.

- **Archived checkpoints.** The RN101 audit uses CC3M split labels as proxies for pretraining exposure. Image-source differences can also affect attack scores.
- **Paired projection heads.** The encoders remain frozen. Membership refers to inclusion in the training set shared by the teacher and student projections. These results apply to the added projection stage.

## Installation

Run the commands below from the repository root in a Bash shell.

### Original training environment

Use Conda to create the environment described in [environments.yml](environments.yml).

```bash
conda env create -f environments.yml
conda activate MemPrivacy-preserving
```

The training environment pins Python 3.8 and older numerical libraries. For the newer evaluations, use Python 3.11 or later where the code calls `hashlib.file_digest` and NumPy 2.x where it calls `numpy.trapezoid`. The [smoke test](#quick-start) only needs NumPy, SciPy, and scikit-learn.

### Local paths and inputs

- Replace `[path/to/MemPrivacy-preserving/]` and machine-specific interpreter paths in the original launchers with your local paths. Check dataset and checkpoint names before training.
- The additional drivers accept `MODEL_PYTHON` to select a Python executable. `MEMP_ASSETS_DIR` defaults to `local_inputs/`. For archive checks, set `PAPER_PDF` to the historical manuscript that matches the saved tables and logs.
- Full runs require local data, model weights, and experiment records. The RN101 inference, refitting, and sensitivity stages also require CUDA.

## Project Structure

| Path | Contents |
| --- | --- |
| [src/](src/), [training/](training/), [utils/](utils/) | Model code, training routines, and shared utilities |
| [experiments/](experiments/) | Attack launchers, downstream tasks, and experiment-specific outputs |
| [script/](script/) | Training, evaluation, and reproduction drivers |
| [mia_attacks_tools/](mia_attacks_tools/) | Membership inference models and data preparation |
| [Additional-experiments/](Additional-experiments/) | Supplementary baseline implementations and notebooks |
| [assets/](assets/) | Membership, distillation, classification, and retrieval metrics |
| [downstream_tasks/](downstream_tasks/) | Downstream task data files |
| [KD_using_KL_Divergence/](KD_using_KL_Divergence/) | KD with Kullback–Leibler (KL) divergence correction |

Keep datasets, checkpoints, logs, and generated results local. The original scripts use paths such as `datasets/`, `pretrained_models/`, `logs/`, and `results/`. The additional drivers write under `experiments/<workflow>/`.

## Quick Start

The RN101 smoke test uses synthetic scores in memory. It checks tied scores, false-positive budgets, threshold calibration, exact bounds, and bootstrap intervals. It needs no model, dataset, GPU, or network access once the packages are installed.

```bash
# Skip these two lines if a compatible Python environment is already active.
conda create -n memprivacy-roc -c conda-forge python=3.12 numpy scipy scikit-learn
conda activate memprivacy-roc

bash script/rn101_low_fpr/run.sh --help
bash script/rn101_low_fpr/run.sh smoke
```

The `smoke` stage prints the following confirmation.

```text
PASS: grouped ROC ties, budgets, calibration, exact bounds and bootstrap
```

## Usage

### Membership inference

The [original attack launcher](experiments/run_mia_attack.sh) uses CC3M training and validation data, MS COCO 2017, Flickr8k sketch data, and ImageNet-Sketch embeddings. Its input groups differ from the [RN101 low-FPR protocol](#rn101-low-fpr-protocol).

Point `CLIP_MIA_DIR` at the absolute path to `mia_attacks_tools/` in this checkout. Update the Conda, data, and output paths in the launcher and in `mia_attacks_tools/main.py`. The `--model` argument selects a checkpoint from `MODEL_DIR`.

```bash
bash experiments/run_mia_attack.sh \
  --model Efficientnet_b0_imagenet_kd.pt \
  --hyper-lambda 0.46 \
  --batch-size 32 \
  --workers 2
```

The launcher writes attack checkpoints to `results/attack_results/{model_name}_mia_ret.pt` and metrics to `results/mia_results/`.

For a separate example of metric calculation and Excel export with **synthetic data**, run the metrics module.

```bash
python assets/mia_evaluate_metrics.py
```

### Knowledge distillation training

Use the [baseline scripts](script/baseline/) or train students with [RN101](script/RN101_KD/) and [ViT-B-16](script/ViT_B_16_KD/) teachers. [script/methods/](script/methods/) includes ICL, FD, and CRD. After configuring the local paths, choose a training run.

```bash
# RN50 baseline
bash script/baseline/RN50_imagenet_baseline.sh

# EfficientNet-B0 student with an RN101 teacher
bash script/RN101_KD/efficientnet_b0_imagenet_kd.sh
```

### Experiment management

The manager executes the selected launcher directly. For the `run` example, use a local executable script with a Bash shebang and the correct paths.

```bash
python3 script/utils/experiment_manager.py --logs-dir logs list
python3 script/utils/experiment_manager.py --logs-dir logs run \
  script/baseline/RN50_imagenet_baseline.sh --strategy backup
```

### Downstream tasks

The downstream scripts are templates. Both require `--config`, a local `utils.metrics.MetricsCalculator` implementation, and model and dataset loaders for your setup. Supply your own classification YAML and adapt the [retrieval configuration](experiments/downstream_tasks/configs/retrieval_config.yaml).

```bash
python experiments/downstream_tasks/zero_shot_classification.py \
  --config /path/to/classification.yaml

python experiments/downstream_tasks/zero_shot_image_text_retrieval.py \
  --config experiments/downstream_tasks/configs/retrieval_config.yaml
```

## Additional experiments

Run each command only after preparing the driver and its local inputs. A saved score bundle lets you replay the statistics without repeating model inference. Keep its metadata and sample IDs with the scores.

| Workflow | Driver | Availability |
| --- | --- | --- |
| Paired KD | [script/kd_comparison/run.sh](script/kd_comparison/run.sh) | Included |
| Table II refit | `script/kd_inverted_tableII/run.sh` | Supply separately |
| RN101 low-FPR audit | [script/rn101_low_fpr/run.sh](script/rn101_low_fpr/run.sh) | Included |
| Adaptive MIA | `script/adaptive_mia_audit/run.sh` | Supply separately |
| Inverted MIA | [script/inverted_mia_audit/run.sh](script/inverted_mia_audit/run.sh) | Included |

Full KD and RN101 computation also use the local evaluation helper `experiments/reviewer_revision/tableII_fig5/recheck/evaluate.py`.

### Paired KD and Table II refit

The paired study compares six student objectives with a shared teacher reference. It keeps the encoders frozen and varies how the projection heads receive supervision.

| Method | Supervision or role |
| --- | --- |
| Teacher | Reference projection for each teacher group |
| Vanilla KD | Conventional distillation baseline |
| DMP-ref | Teacher predictions on a disjoint reference set |
| SELENA-OOF | Out-of-fold predictions from submodels trained without the target example |
| TinyCLIP-AM | Image–text affinity matching |
| PromptKD-KL | KL matching over shared text features |
| Ours-head | Projection-stage version of the proposed cross-modal method |

[config.py](script/kd_comparison/config.py) lists five ViT-B-16 and three RN101 student configurations. [stats_kd.py](script/kd_comparison/stats_kd.py) defines the shared seeds `17, 29, 43, 71, 101`.

```bash
bash script/kd_comparison/run.sh compute
bash script/kd_comparison/run.sh check
bash script/kd_comparison/run.sh archive
```

- `compute` prepares frozen features, hashes input files, fits paired heads, aggregates results, and checks saved scores.
- `check` repeats aggregation and score checks using existing outputs.
- `archive` additionally needs the historical logs and the local `experiments/reviewer_revision/tableII_fig5/extract.py` helper.

The separate Table II driver refits the heads and evaluates both score directions. Choose `compute` for a fresh refit. Use `scores` only when the refit, its input audit, the endpoint records, and `experiments/kd_comparison/tables/macro.csv` are already available.

```bash
bash script/kd_inverted_tableII/run.sh compute
```

```bash
# Alternative for an existing refit
bash script/kd_inverted_tableII/run.sh scores
```

### RN101 low-FPR protocol

This audit compares RN101 with EfficientNet-B0, MobileNetV3, and MobileViT-S on the same CC3M image–caption pairs. The archived split uses 50,000 candidate members and 4,166 candidate nonmembers, with one caption per image.

```bash
bash script/rn101_low_fpr/run.sh --help
bash script/rn101_low_fpr/run.sh archive
bash script/rn101_low_fpr/run.sh compute
bash script/rn101_low_fpr/run.sh audit
```

| Stage | Inputs and behavior |
| --- | --- |
| `archive` | Checks the historical PDF against saved logs using `pdftotext`. The parser expects the original table layout on page 11. |
| `compute` | Uses verified local CC3M shards, inventories, and checkpoints. Runs inference, pooling, refitting, sensitivity analysis, and scoring offline. |
| `scores` | Recomputes ROC summaries, bootstrap intervals, and calibration estimates from the local score pool and image index. |
| `audit` | Checks empirical and calibrated tables against `CLIP_Low_FPR_Uncertainty_Kit.zip` in `MEMP_ASSETS_DIR` and exports scores. |
| `smoke` | Tests the statistical rules on synthetic scores. |

The RN101 statistics appear in `experiments/rn101_low_fpr/data/`, including `summary.csv`, `empirical.csv`, and `calibrated.csv`. To rebuild them from local scores, run the `scores` stage.

```bash
bash script/rn101_low_fpr/run.sh scores
```

If the cache is missing, review the `download` and `original-urls` stages in the driver before using them. Both access the network.

### Adaptive and inverted evaluation

The full adaptive workflow uses the paired heads, the Table II refit input audit, the original model measurements, and the RN101 sensitivity pool. The inversion workflow uses the adaptive outputs and checks the Table II and RN101 archives against the same historical manuscript.

```bash
# Requires the separate adaptive driver
bash script/adaptive_mia_audit/run.sh compute

# Rebuild and verify the inversion results
bash script/inverted_mia_audit/run.sh project
bash script/inverted_mia_audit/run.sh plots
bash script/inverted_mia_audit/run.sh verify
```

Check [settings.py](script/inverted_mia_audit/settings.py) for local reference paths. The inversion checks use `Additional-experiments/CLIP-MIA/main.py` and `Additional-experiments/openlvlm-mia/main.py`. Provide the expected scoring kit through `INVERTED_MIA_KIT` or its default path, `local_inputs/Inverted_MIA_Reproduction_Kit.zip`.

If the matching score bundles, metadata, and reference code are already available, replay the relevant workflow.

```bash
bash script/adaptive_mia_audit/run.sh scores
bash script/inverted_mia_audit/run.sh scores
```

### Standalone inversion check

The separate inversion utility accepts CSV files with the header `sample_id,y_true,score` or `sample_id,y_true,score,pred`. Keep calibration and test IDs disjoint.

| Column | Meaning |
| --- | --- |
| `sample_id` | Unique identifier for the sample |
| `y_true` | Membership label, `1` for a member and `0` for a nonmember |
| `score` | Original continuous attack score |
| `pred` | Optional original binary decision. Supply the original decision threshold if this column is absent. |

Complementing all binary decisions gives `1 − MIAcc`. Reversing the score order gives `1 − AUC` when ties receive half credit. Selecting the better direction using test labels is an **oracle diagnostic**. For a deployable attack, select the direction and threshold on the calibration partition and freeze both before testing. Recompute low-FPR detection rates after reversing scores.

## Evaluation Metrics

### Membership inference

| Metric | Interpretation |
| --- | --- |
| MIAcc | Fraction of correctly predicted membership labels. Report class counts when the groups are imbalanced. |
| Balanced accuracy | Mean of the member and nonmember recall rates. |
| AUC | Area under the receiver operating characteristic (ROC) curve. It measures how often a member outranks a nonmember, counting ties as one half. |
| TPR at an FPR cap | True positive rate (TPR) at the last attainable empirical ROC point within the false positive rate (FPR) budget. The RN101 audit uses 0.01%, 0.1%, 1%, 5%, and 10%. |
| Precision and F1 | Precision measures the fraction of predicted members that are actual members. F1 is the harmonic mean of precision and recall. |

Keep tied scores together. Report true positives (TP), false positives (FP), and both denominators. With `P` members and `N` nonmembers, `TPR = TP / P` and `FPR = FP / N`. At an FPR cap `α` expressed as a proportion, the budget is `floor(α × N)`.

With 4,166 nonmembers, the 0.01%, 0.1%, and 1% caps permit **0, 4, and 41 false positives**, respectively. One false positive already gives an empirical FPR of about 0.024%. Zero observed false positives do not establish a zero population FPR.

Report empirical ROC points separately from fixed-threshold estimates. For the latter, apply the calibration threshold unchanged to the test set and report the observed test FPR.

### Task utility and distillation

- **Classification** — Top-1, Top-5, and Top-10 accuracy on ImageNet-1K.
- **Retrieval** — Recall@1, Recall@5, and Recall@10 in both directions on Flickr30k. Mean recall averages the six values.
- **Distillation** — KL divergence measures disagreement between predictions. Cosine similarity measures feature alignment. Temperature controls the concentration of the softmax distribution.

The [assets/](assets/) directory contains the [KD](assets/kd_defense_evaluate_metrics.py), [membership inference](assets/mia_evaluate_metrics.py), [classification](assets/zero_shot_classification_metrics.py), and [retrieval](assets/zero_shot_image_text_retrieval_metrics.py) metrics modules. Output formats vary by workflow and include Excel workbooks, CSV tables, and score arrays.

## Reference Resources

- **Knowledge distillation** — [CLIP-KD](https://github.com/winycg/CLIP-KD) · [Code guide](https://zread.ai/winycg/CLIP-KD)
- **Membership inference** — [CLIP-MIA](https://github.com/reds-lab/CLIP-MIA) · [Code guide](https://zread.ai/reds-lab/CLIP-MIA)

Use only data and models you are authorized to evaluate. Keep private samples, credentials, and per-image membership scores out of public commits.
