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

### Technology Stack

- PyTorch, OpenCLIP
- Multimodal knowledge distillation, Cross-modal distillation
- Self-supervised contrastive learning

---

## Installation

### Requirements

- Python 3.8+
- PyTorch 1.12+
- CUDA 11.3+ (GPU recommended)
- 16GB+ RAM

### Install Dependencies

**Recommended: Use Conda**

```bash
conda env create -f environments.yml
conda activate MemPrivacy-preserving
```

**Alternative: Use pip**

```bash
pip install -r <(grep -A 1000 "pip:" environments.yml | grep "^\s*-" | sed 's/^\s*-\s*//')
```

The `environments.yml` consolidates all dependencies from `requirements.txt`, `requirements-training.txt`, `requirements-test.txt`, and `mia_attacks_tools/environment.yml`.

---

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

---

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
    --hyper-lambda 1.5 \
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

If you encounter "Experiment already exists" error:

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

---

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

---

## Reference Resources

### Knowledge Distillation
- [CLIP-KD](https://github.com/winycg/CLIP-KD) | [Interpretation](https://zread.ai/winycg/CLIP-KD)

### Membership Inference Attacks
- [CLIP-MIA](https://github.com/reds-lab/CLIP-MIA) | [Interpretation](https://zread.ai/reds-lab/CLIP-MIA)

### Downstream Tasks
- [COSMOS](https://github.com/ExplainableML/cosmos) | [Interpretation](https://zread.ai/ExplainableML/cosmos)

### Defense Mechanisms
- [DIME-FM-Refined](https://github.com/prettyde/DIME-FM-Refined)
- [MIA in KD](https://github.com/neurips-submission-mia-in-kd/On-Membership-Inference-Attacks-in-Knowledge-Distillation)

---

## Single GPU Support

This project supports single GPU training:
- Batch size: 32/16 (reduced from 128/256)
- Workers: 4/2 (reduced from 16/32)
- Command: `python -m` instead of `torchrun`

For details, see `SINGLE_GPU_MODIFICATIONS.md`.

---

## Contributing

1. Follow project code style and conventions
2. Add type annotations (English) for all Python functions/classes
3. Provide detailed docstrings
4. Write unit tests
5. Follow privacy-first principles

---

## License

MIT License

---

**Note**: This project focuses on privacy protection research. Please ensure compliance with relevant privacy protection regulations and ethical guidelines during use.
