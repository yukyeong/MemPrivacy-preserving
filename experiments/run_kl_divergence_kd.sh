#!/bin/bash

# KL Divergence Knowledge Distillation Training Script
# This script demonstrates how to train a student model using KL divergence
# knowledge distillation for defending against membership inference attacks.

set -e  # Exit on any error

# Configuration
EXPERIMENT_NAME="kl_divergence_kd_$(date +%Y%m%d_%H%M%S)"
LOG_DIR="./logs/${EXPERIMENT_NAME}"
CHECKPOINT_DIR="./checkpoints/${EXPERIMENT_NAME}"
CONFIG_FILE="./experiments/configs/kl_kd_config.yaml"

# Create directories
mkdir -p ${LOG_DIR}
mkdir -p ${CHECKPOINT_DIR}

# Set environment variables
export CUDA_VISIBLE_DEVICES=0
export MASTER_PORT=29500
export MASTER_ADDR=127.0.0.1

# Training parameters
BATCH_SIZE=32
LEARNING_RATE=1e-3
EPOCHS=32
WARMUP_STEPS=10000
TEACHER_MODEL="ViT-B-32"
STUDENT_MODEL="ViT-T-16"
TEACHER_CHECKPOINT="./pretrained_models/ViT-B-32_lion-400m_e32.pt"

# Data paths (update these paths according to your setup)
TRAIN_DATA="datasets/cc3m_train.csv,datasets/cc12m.csv"
VAL_DATA="datasets/cc3m_val.csv"
DATA_ROOT="datasets/cc3m/images/,datasets/cc12m/images/"
VAL_DATA_ROOT="datasets/cc3m/images/"
IMAGENET_VAL="datasets/imagenet/val/"

# KL Divergence specific parameters
ALPHA_ICL=1.0
ALPHA_KL=0.5
ALPHA_TASK=0.5
ALPHA_PRIVACY=0.1
TEMPERATURE=4.0
NOISE_SCALE=0.01

echo "Starting KL Divergence Knowledge Distillation Training"
echo "Experiment: ${EXPERIMENT_NAME}"
echo "Teacher Model: ${TEACHER_MODEL}"
echo "Student Model: ${STUDENT_MODEL}"
echo "Batch Size: ${BATCH_SIZE}"
echo "Learning Rate: ${LEARNING_RATE}"
echo "Epochs: ${EPOCHS}"

# Run training with single GPU
python -m training.main_kd \
    --save-frequency 1 \
    --zeroshot-frequency 1 \
    --report-to tensorboard \
    --train-data="${TRAIN_DATA}" \
    --val-data="${VAL_DATA}" \
    --data-root "${DATA_ROOT}" \
    --val-data-root "${VAL_DATA_ROOT}" \
    --csv-img-key filepath \
    --csv-caption-key title \
    --imagenet-val="${IMAGENET_VAL}" \
    --warmup ${WARMUP_STEPS} \
    --batch-size=${BATCH_SIZE} \
    --lr=${LEARNING_RATE} \
    --wd=0.1 \
    --epochs ${EPOCHS} \
    --workers=2 \
    --model ${STUDENT_MODEL} \
    --t-model ${TEACHER_MODEL} \
    --t-model-checkpoint ${TEACHER_CHECKPOINT} \
    --logs ${LOG_DIR} \
    --alpha_icl_loss ${ALPHA_ICL} \
    --alpha_kl_loss ${ALPHA_KL} \
    --alpha_task_loss ${ALPHA_TASK} \
    --alpha_privacy_loss ${ALPHA_PRIVACY} \
    --temperature ${TEMPERATURE} \
    --noise_scale ${NOISE_SCALE} \
    --tag kl_divergence_kd \
    --name ${EXPERIMENT_NAME}

echo "Training completed!"
echo "Logs saved to: ${LOG_DIR}"
echo "Checkpoints saved to: ${CHECKPOINT_DIR}"

# Run evaluation
echo "Running evaluation..."
python experiments/evaluate_kl_kd.py \
    --checkpoint "${CHECKPOINT_DIR}/epoch_latest.pt" \
    --config ${CONFIG_FILE} \
    --output-dir "${LOG_DIR}/evaluation"

echo "Evaluation completed!"
echo "Results saved to: ${LOG_DIR}/evaluation"

