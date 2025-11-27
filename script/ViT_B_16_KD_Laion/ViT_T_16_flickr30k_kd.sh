#!/bin/bash
# Knowledge Distillation Training Script for ViT-T-16 on Flickr30k
# Teacher Model: ViT-B-16 (pretrained)
# Student Model: ViT-T-16
# Dataset: Flickr30k_Captains
# Epochs: 10

# Remove old experiment directory if it exists
EXPERIMENT_NAME="ViT_T_16_flickr30k_vit_b_16_kd_laion"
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
    --model ViT-T-16 \
    --t-model ViT-B-16 \
    --t-model-checkpoint [path/to/MemPrivacy-preserving/]pretrained_models/ViT-B-16_lion-400m_e32.pt \
    --logs [path/to/MemPrivacy-preserving/]logs \
    --alpha_ckd_loss 1.0 \
    --alpha_icl_loss 1.0 \
    --alpha_clastask_loss 1.0 \
    --t-eval \
    --tag ViT_T_16_flickr30k_vit_b_16_kd_laion \
    --name ViT_T_16_flickr30k_vit_b_16_kd_laion \
    --final-model-path [path/to/MemPrivacy-preserving/]results/defense_results/privacy-protected_student_models/ViT_T_16_flickr30k_vit_b_16_kd_laion.pt
