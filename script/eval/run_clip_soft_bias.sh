#!/bin/bash

# CLIP Soft Bias Calculator Script
# This script runs the CLIP soft bias calculation for teacher and student models

# Configuration
TEACHER_MODEL="[path/to/MemPrivacy-preserving/]pretrained_models/ViT_B_16_cc3m_12m_ep32.pt"
STUDENT_MODEL="[path/to/MemPrivacy-preserving/]pretrained_models/ViT_T_cc3m_12m_ep32.pt"
DATASET="[path/to/MemPrivacy-preserving/]datasets/Imagenet-1k"
OUTPUT="[path/to/MemPrivacy-preserving/]results/clip_soft_bias_comparison.xlsx"

# Create results directory if it doesn't exist
mkdir -p [path/to/MemPrivacy-preserving/]results

# Run the calculation
cd [path/to/MemPrivacy-preserving/]script/eval

python clip_soft_bias.py \
    --teacher-model "$TEACHER_MODEL" \
    --student-model "$STUDENT_MODEL" \
    --dataset "$DATASET" \
    --output "$OUTPUT" \
    --classes airplane automobile bird cat deer dog frog horse ship truck \
    --model-name "ViT-B-32" \
    --pretrained "laion2b_s34b_b79k" \
    --max-samples 1000 \
    --batch-size 32

echo "CLIP soft bias calculation completed!"
echo "Results saved to: $OUTPUT"
