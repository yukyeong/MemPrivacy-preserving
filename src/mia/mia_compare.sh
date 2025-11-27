#!/bin/bash

# Membership Inference Attack Comparison and Evaluation Script
# This script runs mia_attacks attacks and evaluates the results using comprehensive metrics

set -e

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CLIP_MIA_DIR="$PROJECT_ROOT/mia_attacks"
LOG_DIR="$PROJECT_ROOT/logs"
RESULTS_DIR="$PROJECT_ROOT/results/mia_results"
EVAL_SCRIPT="$PROJECT_ROOT/script/eval/mia_eval.py"

# Create directories if they don't exist
mkdir -p "$LOG_DIR"
mkdir -p "$RESULTS_DIR"

# Default parameters
MODEL="${MODEL:-RN101}"
PRETRAINED="${PRETRAINED:-laion400m_e32}"
NT_LENGTH="${NT_LENGTH:-3000}"
T_LENGTH="${T_LENGTH:-5000}"
EVAL_LENGTH="${EVAL_LENGTH:-2000}"
HYPER_LAMBDA="${HYPER_LAMBDA:-0.5}"
BATCH_SIZE="${BATCH_SIZE:-1024}"
NT_BATCH_SIZE="${NT_BATCH_SIZE:-10000}"
SEED="${SEED:-0}"

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            MODEL="$2"
            shift 2
            ;;
        --pretrained)
            PRETRAINED="$2"
            shift 2
            ;;
        --nt-length)
            NT_LENGTH="$2"
            shift 2
            ;;
        --t-length)
            T_LENGTH="$2"
            shift 2
            ;;
        --eval-length)
            EVAL_LENGTH="$2"
            shift 2
            ;;
        --hyper-lambda)
            HYPER_LAMBDA="$2"
            shift 2
            ;;
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --nt-batch-size)
            NT_BATCH_SIZE="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --train-data)
            TRAIN_DATA="$2"
            shift 2
            ;;
        --val-data)
            VAL_DATA="$2"
            shift 2
            ;;
        --train-num-samples)
            TRAIN_NUM_SAMPLES="$2"
            shift 2
            ;;
        --val-num-samples)
            VAL_NUM_SAMPLES="$2"
            shift 2
            ;;
        --results-dir)
            RESULTS_DIR="$2"
            shift 2
            ;;
        --log-dir)
            LOG_DIR="$2"
            shift 2
            ;;
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --model MODEL              Target model (default: RN101)"
            echo "  --pretrained PRETRAINED     Pretrained model tag (default: laion400m_e32)"
            echo "  --nt-length N              Non-train set size (default: 3000)"
            echo "  --t-length N               Train set size (default: 5000)"
            echo "  --eval-length N            Evaluation set size (default: 2000)"
            echo "  --hyper-lambda FLOAT       Hyperparameter lambda (default: 0.5)"
            echo "  --batch-size N             Batch size (default: 1024)"
            echo "  --nt-batch-size N          Non-train batch size (default: 10000)"
            echo "  --seed N                   Random seed (default: 0)"
            echo "  --train-data PATH          Training data path"
            echo "  --val-data PATH            Validation data path"
            echo "  --train-num-samples N      Number of training samples"
            echo "  --val-num-samples N        Number of validation samples"
            echo "  --results-dir PATH         Results directory (default: results/mia_results)"
            echo "  --log-dir PATH             Log directory (default: logs)"
            echo "  --help                     Show this help message"
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Set up logging
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/mia_compare_${MODEL}_${TIMESTAMP}.log"
METRICS_FILE="$RESULTS_DIR/mia_metrics_${MODEL}_${TIMESTAMP}.txt"

echo "=========================================="
echo "MIA Attack Comparison and Evaluation"
echo "=========================================="
echo "Model: $MODEL"
echo "Pretrained: $PRETRAINED"
echo "Non-train length: $NT_LENGTH"
echo "Train length: $T_LENGTH"
echo "Eval length: $EVAL_LENGTH"
echo "Hyper-lambda: $HYPER_LAMBDA"
echo "Log file: $LOG_FILE"
echo "Results directory: $RESULTS_DIR"
echo "=========================================="

# Change to mia_attacks directory
cd "$CLIP_MIA_DIR"

# Build command arguments
CMD_ARGS=(
    --model "$MODEL"
    --pretrained "$PRETRAINED"
    --nt-length "$NT_LENGTH"
    --t-length "$T_LENGTH"
    --eval-length "$EVAL_LENGTH"
    --hyper-lambda "$HYPER_LAMBDA"
    --batch-size "$BATCH_SIZE"
    --nt-batch-size "$NT_BATCH_SIZE"
    --seed "$SEED"
)

# Add optional arguments if provided
if [ -n "$TRAIN_DATA" ]; then
    CMD_ARGS+=(--train-data "$TRAIN_DATA")
fi

if [ -n "$VAL_DATA" ]; then
    CMD_ARGS+=(--val-data "$VAL_DATA")
fi

if [ -n "$TRAIN_NUM_SAMPLES" ]; then
    CMD_ARGS+=(--train-num-samples "$TRAIN_NUM_SAMPLES")
fi

if [ -n "$VAL_NUM_SAMPLES" ]; then
    CMD_ARGS+=(--val-num-samples "$VAL_NUM_SAMPLES")
fi

# Run the attack
echo "Starting MIA attack..."
echo "Command: python main.py ${CMD_ARGS[*]}"
echo ""

python main.py "${CMD_ARGS[@]}" 2>&1 | tee "$LOG_FILE"

# Extract metrics from log file if needed
echo ""
echo "=========================================="
echo "Attack completed!"
echo "=========================================="
echo "Log file: $LOG_FILE"
echo "Results directory: $RESULTS_DIR"
echo ""
echo "Metrics have been printed to the console and saved to the log file."
echo "The comprehensive evaluation includes:"
echo "  - ACC (MIAacc Accuracy)"
echo "  - AUC (Area Under Curve)"
echo "  - TPR@1%FPR, TPR@5%FPR, TPR@10%FPR"
echo "  - Precision"
echo "  - F1-Score"
echo "  - Recall"
echo "  - Confusion Matrix"
echo "=========================================="

