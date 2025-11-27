#!/bin/bash

# Knowledge Distillation Defense Experiment Script
# This script runs KD defense experiments against MIA attacks

set -e

# Configuration
EXPERIMENT_NAME="kd_defense_experiment"
LOG_DIR="logs"
RESULTS_DIR="results/defense_results"
CONFIG_FILE="experiments/configs/defense_config.yaml"

# Create directories if they don't exist
mkdir -p $LOG_DIR
mkdir -p $RESULTS_DIR

# Set up logging
LOG_FILE="$LOG_DIR/kd_defense_$(date +%Y%m%d_%H%M%S).log"

echo "Starting KD Defense Experiment..."
echo "Log file: $LOG_FILE"
echo "Results directory: $RESULTS_DIR"

# Run the defense experiment
python -m src.defense.kd_defense \
    --config $CONFIG_FILE \
    --experiment_name $EXPERIMENT_NAME \
    --log_file $LOG_FILE \
    --results_dir $RESULTS_DIR \
    --device cuda \
    --batch_size 32 \
    --num_epochs 20 \
    --learning_rate 1e-4 \
    --privacy_weight 0.1

echo "KD Defense Experiment completed!"
echo "Results saved to: $RESULTS_DIR"
echo "Log saved to: $LOG_FILE"















