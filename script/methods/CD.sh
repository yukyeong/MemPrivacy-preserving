#!/bin/bash
# Cross KD Loss (CD) Training Script
# Total Loss (Cross KD Loss) = ckd_loss + kl_loss + fd_loss * alpha_fd_loss + alpha_clastask_loss * task_loss
#
# This script implements Cross Knowledge Distillation (CD) method that combines:
# - CRD loss (ckd_loss) with weight alpha_ckd_loss=1.0 (from CRD.sh)
#   Reference: [path/to/MemPrivacy-preserving/]script/methods/CRD.sh
# - KL divergence loss (kl_loss) with weight 1.0 (raw KL loss, not weighted)
#   Reference: [path/to/MemPrivacy-preserving/]src/kd/kd_using_kl_divergence.py
# - Feature Distillation loss (fd_loss) with weight alpha_fd_loss (typically 2000.0)
#   FD loss measures the MSE between normalized student and teacher features
#   Reference: src/open_clip/loss.py
# - Task loss (clastask_loss) with weight alpha_clastask_loss (typically 100.0)
#   Task loss includes zero-shot image classification and zero-shot image-text retrieval losses
#
# Loss Weight Parameters (can be adjusted based on experiments):
# - alpha_ckd_loss: 1.0 (fixed, from CRD.sh, applied to ckd_loss in loss.py)
# - alpha_fd_loss: 2000.0 (adjustable, applied to fd_loss in loss.py)
#   Typical values from RN101_KD scripts: alpha_fd_loss=2000.0
# - alpha_clastask_loss: 100.0 (adjustable, applied to task_loss in loss.py)
#   Typical values from RN101_KD scripts: alpha_clastask_loss=100.0
# - kl_loss: 1.0 (not weighted, raw KL divergence loss)
#
# Note: The actual loss computation is implemented in:
#       - src/open_clip/loss.py: Computes ckd_loss, fd_loss, task_loss (already weighted)
#       - src/training/train.py: Combines losses into total_loss using the formula above
#       - src/kd/kd_using_kl_divergence.py: KL divergence loss implementation
#
# Implementation details:
# - In loss.py, losses are weighted before returning:
#   * task_loss = alpha_clastask_loss * raw_task_loss
#   * ckd_loss = alpha_ckd_loss * raw_ckd_loss
#   * fd_loss = alpha_fd_loss * raw_fd_loss
#   * kl_loss = raw_kl_loss (not weighted)
# - In train.py, total_loss = ckd_loss + kl_loss + fd_loss + task_loss
#   Since losses are already weighted in loss.py, this matches the formula:
#   Total Loss = ckd_loss + kl_loss + fd_loss * alpha_fd_loss + alpha_clastask_loss * task_loss
#
# The alpha_fd_loss and alpha_clastask_loss values can be adjusted based on experiments
# in RN101_KD, ViT_B_16_KD, ViT_B_16_KD_Laion, and ViT_L_14_KD_Laion directories.
# Typical values from RN101_KD scripts:
#   - alpha_fd_loss: 2000.0
#   - alpha_clastask_loss: 100.0

cd src
python -m training.main_kd \
    --save-frequency 1 \
    --zeroshot-frequency 1 \
    --report-to tensorboard \
    --train-data="[path/to/MemPrivacy-preserving/]datasets/CC3M,[path/to/MemPrivacy-preserving/]datasets/CC12M"  \
    --val-data="[path/to/MemPrivacy-preserving/]datasets/cc3m_val"  \
    --data-root [path/to/MemPrivacy-preserving/]datasets/CC3M,[path/to/MemPrivacy-preserving/]datasets/CC12M \
    --val-data-root [path/to/MemPrivacy-preserving/]datasets/cc3m_val \
    --csv-img-key filepath \
    --csv-caption-key title \
    --imagenet-val=path/to/imagenet/val/ \
    --warmup 10000 \
    --batch-size=32 \
    --lr=1e-3 \
    --wd=0.1 \
    --epochs 32 \
    --workers=2 \
    --model ViT-T-16 \
    --t-model ViT-B-16 \
    --t-model-checkpoint ./pretrained_models/vit_b_16.pt \
    --logs path/to/logs/ \
    --alpha_ckd_loss 1.0 \
    --alpha_icl_loss 1.0 \
    --tag distill-cd

