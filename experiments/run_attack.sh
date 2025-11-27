#!/bin/bash

# Membership Inference Attack Experiment Script
# This script runs MIA attacks on CLIP models to evaluate privacy vulnerabilities

set -e

# Configuration
EXPERIMENT_NAME="mia_attack_experiment"
LOG_DIR="logs"
RESULTS_DIR="results/attack_results"
CONFIG_FILE="experiments/configs/attack_config.yaml"

# Create directories if they don't exist
mkdir -p $LOG_DIR
mkdir -p $RESULTS_DIR

# Set up logging
LOG_FILE="$LOG_DIR/mia_attack_$(date +%Y%m%d_%H%M%S).log"

echo "Starting MIA Attack Experiment..."
echo "Log file: $LOG_FILE"
echo "Results directory: $RESULTS_DIR"

# Run the attack experiment
python -m src.mia.attack \
    --config $CONFIG_FILE \
    --experiment_name $EXPERIMENT_NAME \
    --log_file $LOG_FILE \
    --results_dir $RESULTS_DIR \
    --device cuda \
    --batch_size 32 \
    --num_epochs 10 \
    --learning_rate 1e-4

echo "MIA Attack Experiment completed!"
echo "Results saved to: $RESULTS_DIR"
echo "Log saved to: $LOG_FILE"















