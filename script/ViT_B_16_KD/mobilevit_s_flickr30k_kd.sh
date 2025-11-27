#!/bin/bash
# Knowledge Distillation Training Script for MobileViT-S on Flickr30k
# Teacher Model: MobileViT_S_cc3m_12m_flickr30k_ep50.pt
# Student Model: MobileViT-S (timm-mobilevit_s)
# Dataset: Flickr30k_Captains
# Epochs: 10

# Remove old experiment directory if it exists
EXPERIMENT_NAME="MobileViT_S_flickr30k_kd"
LOG_DIR="[path/to/MemPrivacy-preserving/]logs/${EXPERIMENT_NAME}"
if [ -d "$LOG_DIR" ]; then
    echo "Removing old experiment directory: $LOG_DIR"
    rm -rf "$LOG_DIR"
fi

cd src
python -m training.main_kd \
    --save-frequency 1 \
    --zeroshot-frequency 1 \
    --report-to tensorboard \
    --train-data="[path/to/MemPrivacy-preserving/]datasets/Flickr30k_Captains/train" \
    --data-root [path/to/MemPrivacy-preserving/]datasets/Flickr30k_Captains \
    --dataset-type parquet \
    --train-num-samples 29000 \
    --csv-img-key filepath \
    --csv-caption-key title \
    --flickr30k-val=[path/to/MemPrivacy-preserving/]datasets/Flickr30k_Captains/val \
    --warmup 10000 \
    --batch-size=32 \
    --lr=1e-3 \
    --wd=0.1 \
    --epochs 10 \
    --workers=1 \
    --model timm-mobilevit_s \
    --t-model MobileViT-S \
    --t-model-checkpoint [path/to/MemPrivacy-preserving/]results/defense_results/unimodal_student_models/MobileViT_S_cc3m_12m_flickr30k_ep50.pt \
    --logs [path/to/MemPrivacy-preserving/]logs \
    --alpha_ckd_loss 1.0 \
    --alpha_icl_loss 1.0 \
    --alpha_clastask_loss 1.0 \
    --t-eval \
    --tag MobileViT_S_flickr30k_kd \
    --name MobileViT_S_flickr30k_kd \
    --final-model-path [path/to/MemPrivacy-preserving/]results/defense_results/privacy-protected_student_models/MobileViT_S_flickr30k_kd.pt
