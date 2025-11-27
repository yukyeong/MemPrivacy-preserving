# MemPrivacy-preserving

**Protecting Privacy Against Membership Inference Attacks in Self-supervised Multimodal Contrastive Learning**

## Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Evaluation Metrics](#evaluation-metrics)
- [Reference Resources](#reference-resources)

---

## Overview

This project uses knowledge distillation techniques to defend against Membership Inference Attacks (MIA) on Vision-Language models (CLIP-like models). It provides a complete experimental pipeline for attack methods, distillation defense, and evaluation metrics.

### Key Features

- **Knowledge Distillation Defense**: Multi-teacher knowledge distillation framework
- **MIA Attack Implementation**: Reproduces CLIP-MIA attack methods
- **Privacy Protection**: Improves privacy while maintaining model performance
- **Comprehensive Evaluation**: Attack and defense effectiveness metrics

## Installation

### Requirements

### Install Dependencies

**Recommended: Use Conda**

```bash
conda env create -f environments.yml
conda activate MemPrivacy-preserving
```

## Project Structure

```
MemPrivacy-preserving/
├── src/                    # Source code (kd, mia, defense, utils, training)
├── experiments/            # Experimental scripts (attack, defense, downstream tasks)
├── script/                 # Training/evaluation scripts (baseline, KD methods, eval)
├── mia_attacks_tools/      # MIA attack module (main.py, train_attackmodel.py, etc.)
├── assets/                  # Metrics calculation modules
├── docs/                   # Documentation and notebooks
├── downstream_tasks/       # Zero-shot classification/retrieval tasks
├── KD_using_KL_Divergence/ # KL divergence KD implementation
├── environments.yml        # Consolidated dependencies
└── README.md               # This file
```

**Note**: Datasets, pretrained models, logs, and results are stored outside the `github/` directory at `[path/to/MemPrivacy-preserving/]`.

---

## Quick Start

### 1. Run MIA Attack

```bash
cd [path/to/MemPrivacy-preserving/]experiments
./run_mia_attack.sh --model Efficientnet_b0_imagenet_kd.pt
```

### 2. Run Defense Training

```bash
cd [path/to/MemPrivacy-preserving/]script/baseline
bash RN50_imagenet_baseline.sh
```

### 3. Evaluate Metrics

```bash
# Use metrics modules in assets/
python [path/to/MemPrivacy-preserving/]assets/mia_evaluate_metrics.py
```

## Usage

### MIA Attack Pipeline

The attack pipeline uses:

- **Member dataset**: CC3M training set (`datasets/CC3M`)
- **Non-member dataset**: MSCOCO2017 + ImageNet-Sketch-Embed
- **Validation set**: `datasets/cc3m_val`

**Attack a model:**

```bash
cd [path/to/MemPrivacy-preserving/]experiments
./run_mia_attack.sh --model <model_name>.pt \
    --hyper-lambda 0.46 \
    --batch-size 32 \
    --workers 2
```

**Output**: Attack models saved to `results/attack_results/{model_name}_mia.pt`

### Knowledge Distillation Training

Training scripts are in `script/` directory:

- `baseline/`: Baseline model training
- `RN101_KD/`, `ViT_B_16_KD/`, etc.: Teacher-student KD training
- `methods/`: Different KD methods (ICL, FD, CRD, etc.)

**Example:**

```bash
cd [path/to/MemPrivacy-preserving/]script/RN101_KD
bash efficientnet_b0_imagenet_kd.sh
```

### Experiment Management

```bash
# List experiments
python3 [path/to/MemPrivacy-preserving/]script/utils/experiment_manager.py list

# Run with backup strategy
python3 [path/to/MemPrivacy-preserving/]script/utils/experiment_manager.py run \
    [path/to/MemPrivacy-preserving/]script/baseline/RN50_imagenet_baseline.sh \
    --strategy backup
```

### Downstream Tasks

**Zero-shot classification:**

```bash
python [path/to/MemPrivacy-preserving/]downstream_tasks/zero-shot-prediction.py
```

**Zero-shot retrieval:**

```bash
python [path/to/MemPrivacy-preserving/]experiments/downstream_tasks/zero_shot_retrieval.py
```

## Evaluation Metrics

### MIA Attack Metrics

- **ACC**: Overall classification accuracy
- **AUC**: Area under ROC curve
- **TPR@FPR**: TPR@1%FPR, TPR@5%FPR, TPR@10%FPR
- **Precision, F1-Score**: Classification metrics

### Model Performance Metrics

- **Classification**: Top-1, Top-5, Top-10 accuracy (ImageNet)
- **Retrieval**: R@1, R@5, R@10 (image-to-text, text-to-image)

### Knowledge Distillation Metrics

- **KL Divergence**: Teacher-student divergence
- **Cosine Similarity**: Feature alignment
- **Temperature Scaling**: Softmax temperature parameter

**Metrics modules**: Located in `assets/` directory

- `kd_defense_evaluate_metrics.py`
- `mia_evaluate_metrics.py`
- `zero_shot_classification_metrics.py`
- `zero_shot_image_text_retrieval_metrics.py`

All results are saved to Excel files in `results/` directory.


## Reference Resources

### Knowledge Distillation

- [CLIP-KD](https://github.com/winycg/CLIP-KD) | [Interpretation](https://zread.ai/winycg/CLIP-KD)

### Membership Inference Attacks

- [CLIP-MIA](https://github.com/reds-lab/CLIP-MIA) | [Interpretation](https://zread.ai/reds-lab/CLIP-MIA)



**Note**: This project focuses on privacy protection research. Please ensure compliance with relevant privacy protection regulations and ethical guidelines during use.
