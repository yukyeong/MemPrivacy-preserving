#!/bin/bash
# Membership Inference Attack Script for Privacy-Protected Student Models
# This script runs MIA attacks on all models in the pretrained_models directory
# Features: Progress bars, comprehensive logging, and detailed metrics reporting

set -e

# Configuration
MODEL_DIR="[path/to/MemPrivacy-preserving/]pretrained_models"
ATTACK_SAVE_DIR="[path/to/MemPrivacy-preserving/]results/attack_results"
CLIP_MIA_DIR="[path/to/MemPrivacy-preserving/]mia_attacks"
LOG_DIR="[path/to/MemPrivacy-preserving/]logs/mia_attacks"
RESULTS_DIR="[path/to/MemPrivacy-preserving/]results/mia_results"

# Activate conda environment
# Use the correct method to activate conda in bash scripts
CONDA_BASE="/home/august/miniconda3"
if [ -f "$CONDA_BASE/etc/profile.d/conda.sh" ]; then
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    if conda env list | grep -q "MemPrivacy-preserving"; then
        echo "Activating conda environment: MemPrivacy-preserving"
        conda activate MemPrivacy-preserving
        # Verify activation
        if [ "$CONDA_DEFAULT_ENV" != "MemPrivacy-preserving" ]; then
            echo "Error: Failed to activate conda environment"
            exit 1
        fi
        echo "✓ Conda environment activated: $CONDA_DEFAULT_ENV"
        echo "  Python: $(which python)"
        echo "  Pip: $(which pip)"
    else
        echo "Warning: Conda environment 'MemPrivacy-preserving' not found."
        echo "Please create it first: conda env create -f mia_attacks/environment.yml"
        exit 1
    fi
else
    echo "Warning: Conda initialization script not found at $CONDA_BASE/etc/profile.d/conda.sh"
    echo "Please check your conda installation path."
    exit 1
fi

# Create directories
mkdir -p "$ATTACK_SAVE_DIR"
mkdir -p "$LOG_DIR"
mkdir -p "$RESULTS_DIR"

# Default parameters
HYPER_LAMBDA=0.5
NT_LENGTH=3000
T_LENGTH=5000
EVAL_LENGTH=2000
BATCH_SIZE=32
NT_BATCH_SIZE=32  # Reduced from 10000 to prevent GPU OOM
WORKERS=1  # Use single worker process
SEED=42
TRAIN_NUM_SAMPLES=3000000  # CC3M dataset size (approximately 3M samples)
VAL_NUM_SAMPLES=1000000    # cc3m_val dataset size (approximately 1M samples)

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model)
            SPECIFIC_MODEL="$2"
            shift 2
            ;;
        --hyper-lambda)
            HYPER_LAMBDA="$2"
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
        --batch-size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --nt-batch-size)
            NT_BATCH_SIZE="$2"
            shift 2
            ;;
        --workers)
            WORKERS="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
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
        --help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --model MODEL              Attack a specific model (e.g., Efficientnet_b0_imagenet_kd.pt)"
            echo "  --hyper-lambda FLOAT       Hyperparameter lambda (default: 0.5)"
            echo "  --nt-length N              Non-train set size (default: 3000)"
            echo "  --t-length N               Train set size (default: 5000)"
            echo "  --eval-length N            Evaluation set size (default: 2000)"
            echo "  --batch-size N             Batch size (default: 32)"
            echo "  --nt-batch-size N          Non-train batch size (default: 10000)"
            echo "  --workers N                Number of workers (default: 2)"
            echo "  --seed N                   Random seed (default: 42)"
            echo "  --train-num-samples N      Number of samples in CC3M dataset (default: 3000000)"
            echo "  --val-num-samples N        Number of samples in validation dataset (default: 1000000)"
            echo ""
            echo "Dataset Paths (defaults are set in params.py):"
            echo "  Training: [path/to/MemPrivacy-preserving/]datasets/CC3M"
            echo "  Validation: [path/to/MemPrivacy-preserving/]datasets/cc3m_val"
            echo "  Non-member 1: [path/to/MemPrivacy-preserving/]datasets/MSCOCO2017/train2017"
            echo "  Non-member 2: [path/to/MemPrivacy-preserving/]datasets/Flickr8k_sketch/Images"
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

# Change to mia_attacks directory
cd "$CLIP_MIA_DIR"

# Record overall start time
OVERALL_START_TIME=$(date '+%Y-%m-%d %H:%M:%S')
echo ""
echo "=========================================="
echo "MIA Attack Pipeline Started"
echo "=========================================="
echo "Start Time: $OVERALL_START_TIME"
echo "Configuration:"
echo "  Model Directory: $MODEL_DIR"
echo "  Attack Save Directory: $ATTACK_SAVE_DIR"
echo "  Log Directory: $LOG_DIR"
echo "  Results Directory: $RESULTS_DIR"
echo "  Hyper-lambda: $HYPER_LAMBDA"
echo "  Non-train length: $NT_LENGTH"
echo "  Train length: $T_LENGTH"
echo "  Eval length: $EVAL_LENGTH"
echo "  Batch size: $BATCH_SIZE"
echo "  Workers: $WORKERS"
echo "  Seed: $SEED"
echo "  Train num samples: $TRAIN_NUM_SAMPLES"
echo "  Val num samples: $VAL_NUM_SAMPLES"
echo ""
echo "Dataset Paths:"
echo "  Training: [path/to/MemPrivacy-preserving/]datasets/CC3M"
echo "  Validation: [path/to/MemPrivacy-preserving/]datasets/cc3m_val"
echo "  Non-member 1 (MSCOCO2017): [path/to/MemPrivacy-preserving/]datasets/MSCOCO2017/train2017"
echo "  Non-member 2 (Flickr8k_sketch): [path/to/MemPrivacy-preserving/]datasets/Flickr8k_sketch/Images"
echo "=========================================="
echo ""

# Function to run attack on a single model
run_attack() {
    local model_file="$1"
    local model_name=$(basename "$model_file" .pt)
    local experiment_name="mia_attack_ret_${model_name}"
    local log_file="$LOG_DIR/${experiment_name}.log"
    local result_file="$RESULTS_DIR/${experiment_name}_metrics.txt"
    
    # Remove old experiment directory if it exists (for consistency with KD scripts)
    local exp_log_dir="$LOG_DIR/${experiment_name}"
    if [ -d "$exp_log_dir" ]; then
        echo "Removing old experiment directory: $exp_log_dir"
        rm -rf "$exp_log_dir"
    fi
    
    echo "=========================================="
    echo "Membership Inference Attack"
    echo "=========================================="
    echo "Target Model: $model_name"
    echo "Experiment Name: $experiment_name"
    echo "Log File: $log_file"
    echo "Results File: $result_file"
    echo "Start Time: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "=========================================="
    echo ""
    
    # Use unbuffered Python output to show progress bars in real-time
    # Redirect both stdout and stderr to log file and console
    # Use main.py with checkpoint loading support
    # First, extract model name from checkpoint file
    model_base_name=$(basename "$model_file" .pt)
    
    # Change to mia_attacks directory
    cd "$CLIP_MIA_DIR"
    
    # Run main.py with checkpoint loading
    # Following mia_attacks original parameter structure (https://github.com/reds-lab/mia_attacks)
    python -u main.py \
        --model "$model_base_name" \
        --model-checkpoint "$model_file" \
        \
        --train-data "[path/to/MemPrivacy-preserving/]datasets/CC3M" \
        --val-data "[path/to/MemPrivacy-preserving/]datasets/cc3m_val" \
        --train-num-samples "$TRAIN_NUM_SAMPLES" \
        --val-num-samples "$VAL_NUM_SAMPLES" \
        \
        --val-data-nontrain-1 "[path/to/MemPrivacy-preserving/]datasets/MSCOCO2017/train2017" \
        --nonmember-mscoco "[path/to/MemPrivacy-preserving/]datasets/MSCOCO2017/train2017" \
        --nonmember-mscoco-captions "[path/to/MemPrivacy-preserving/]datasets/MSCOCO2017/captions_train2017.json" \
        --val-data-nontrain-2-images "[path/to/MemPrivacy-preserving/]datasets/Flickr8k_sketch/Images" \
        --val-data-nontrain-2-captions "[path/to/MemPrivacy-preserving/]datasets/Flickr8k_sketch/captions.txt" \
        --nonmember-flickr8k-sketch-images "[path/to/MemPrivacy-preserving/]datasets/Flickr8k_sketch/Images" \
        --nonmember-flickr8k-sketch-captions "[path/to/MemPrivacy-preserving/]datasets/Flickr8k_sketch/captions.txt" \
        \
        --val-data-train-0 "[path/to/MemPrivacy-preserving/]datasets/cc3m-validation" \
        --val-data-train-1 "[path/to/MemPrivacy-preserving/]datasets/MSCOCO2017/val2017" \
        --pseudo-member-mscoco-captions "[path/to/MemPrivacy-preserving/]datasets/MSCOCO2017/instances_val2017.json" \
        --val-data-train-2 "[path/to/MemPrivacy-preserving/]datasets/ImageNet-Sketch-Embed/val_images.parquet" \
        \
        --train-data-eval "[path/to/MemPrivacy-preserving/]datasets/CC3M" \
        --val-data-eval-1 "[path/to/MemPrivacy-preserving/]datasets/cc3m_val" \
        --train-num-samples-eval "$TRAIN_NUM_SAMPLES" \
        --val-num-samples-eval-1 "$VAL_NUM_SAMPLES" \
        \
        --csv-img-key filepath \
        --csv-caption-key title \
        --dataset-type auto \
        \
        --hyper-lambda "$HYPER_LAMBDA" \
        --nt-length "$NT_LENGTH" \
        --t-length "$T_LENGTH" \
        --eval-length "$EVAL_LENGTH" \
        --batch-size "$BATCH_SIZE" \
        --nt-batch-size "$NT_BATCH_SIZE" \
        --workers "$WORKERS" \
        --seed "$SEED" \
        2>&1 | tee "$log_file"
    
    local exit_code=${PIPESTATUS[0]}
    
    echo ""
    echo "=========================================="
    echo "Attack Summary"
    echo "=========================================="
    echo "End Time: $(date '+%Y-%m-%d %H:%M:%S')"
    
    if [ $exit_code -eq 0 ]; then
        echo "✓ Successfully attacked $model_name"
        
        # Extract metrics from log file and save to results file
        if [ -f "$log_file" ]; then
            echo "Extracting metrics from log file..."
            grep -E "\[.*\] MIA Evaluation Metrics:|ACC|AUC|TPR@|Precision|F1-Score|Recall|Confusion Matrix" "$log_file" > "$result_file" 2>/dev/null || true
            echo "Metrics saved to: $result_file"
        fi
        
        echo "Attack model saved to: $ATTACK_SAVE_DIR/${model_name}_mia_ret.pt"
        echo "=========================================="
        return 0
    else
        echo "✗ Failed to attack $model_name (Exit code: $exit_code)"
        echo "Check log file for details: $log_file"
        echo "=========================================="
        return 1
    fi
}

# Run attacks
if [ -n "$SPECIFIC_MODEL" ]; then
    # Attack a specific model
    model_path="$MODEL_DIR/$SPECIFIC_MODEL"
    if [ ! -f "$model_path" ]; then
        echo "Error: Model not found: $model_path"
        exit 1
    fi
    run_attack "$model_path"
else
    # Attack all models in the directory
    echo "Attacking all models in $MODEL_DIR"
    echo ""
    
    failed_models=()
    success_count=0
    
    for model_file in "$MODEL_DIR"/*.pt; do
        if [ -f "$model_file" ]; then
            if run_attack "$model_file"; then
                ((success_count++))
            else
                failed_models+=("$(basename "$model_file")")
            fi
            echo ""
        fi
    done
    
    echo "=========================================="
    echo "Attack Summary"
    echo "=========================================="
    echo "Successful attacks: $success_count"
    if [ ${#failed_models[@]} -gt 0 ]; then
        echo "Failed models:"
        for model in "${failed_models[@]}"; do
            echo "  - $model"
        done
    fi
    echo "=========================================="
fi

# Calculate total execution time
OVERALL_END_TIME=$(date '+%Y-%m-%d %H:%M:%S')
START_SECONDS=$(date -d "$OVERALL_START_TIME" +%s 2>/dev/null || echo 0)
END_SECONDS=$(date -d "$OVERALL_END_TIME" +%s 2>/dev/null || echo 0)
if [ $START_SECONDS -gt 0 ] && [ $END_SECONDS -gt 0 ]; then
    DURATION=$((END_SECONDS - START_SECONDS))
    HOURS=$((DURATION / 3600))
    MINUTES=$(((DURATION % 3600) / 60))
    SECONDS=$((DURATION % 60))
    DURATION_STR="${HOURS}h ${MINUTES}m ${SECONDS}s"
else
    DURATION_STR="N/A"
fi

echo ""
echo "=========================================="
echo "All Attacks Completed!"
echo "=========================================="
echo "Start Time: $OVERALL_START_TIME"
echo "End Time: $OVERALL_END_TIME"
echo "Total Duration: $DURATION_STR"
echo ""
echo "Output Locations:"
echo "  Attack models: $ATTACK_SAVE_DIR"
echo "  Logs: $LOG_DIR"
echo "  Results: $RESULTS_DIR"
echo "=========================================="

