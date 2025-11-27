#!/bin/bash

# Zero-shot Image-Text Retrieval Evaluation Script
# This script evaluates CLIP models on image-text retrieval tasks
# including both image-to-text and text-to-image retrieval.

set -e  # Exit on any error

# Configuration
EXPERIMENT_NAME="retrieval_evaluation_$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="./results/retrieval_results/${EXPERIMENT_NAME}"
CONFIG_FILE="./experiments/downstream_tasks/configs/retrieval_config.yaml"

# Model and checkpoint paths
MODEL_NAME="ViT-B-32"
CHECKPOINT_PATH="./pretrained_models/ViT-B-32_lion-400m_e32.pt"

# Create output directory
mkdir -p ${OUTPUT_DIR}

# Set environment variables
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="${PYTHONPATH}:$(pwd)/src"

echo "Starting Zero-shot Image-Text Retrieval Evaluation"
echo "Experiment: ${EXPERIMENT_NAME}"
echo "Model: ${MODEL_NAME}"
echo "Checkpoint: ${CHECKPOINT_PATH}"
echo "Output Directory: ${OUTPUT_DIR}"

# Run evaluation with different options
echo "Running full evaluation..."

python experiments/downstream_tasks/zero_shot_image_text_retrieval.py \
    --config ${CONFIG_FILE} \
    --model_path ${CHECKPOINT_PATH} \
    --output_dir ${OUTPUT_DIR} \
    --device cuda \
    --visualize

echo "Full evaluation completed!"

# Run evaluation with sample data for testing
echo "Running evaluation with sample data..."

python experiments/downstream_tasks/zero_shot_image_text_retrieval.py \
    --config ${CONFIG_FILE} \
    --model_path ${CHECKPOINT_PATH} \
    --output_dir ${OUTPUT_DIR}/sample_evaluation \
    --device cuda \
    --sample_data \
    --visualize

echo "Sample evaluation completed!"

# Run evaluation on CPU for compatibility testing
echo "Running CPU evaluation..."

python experiments/downstream_tasks/zero_shot_image_text_retrieval.py \
    --config ${CONFIG_FILE} \
    --model_path ${CHECKPOINT_PATH} \
    --output_dir ${OUTPUT_DIR}/cpu_evaluation \
    --device cpu \
    --sample_data

echo "CPU evaluation completed!"

# Generate summary report
echo "Generating summary report..."

python -c "
import json
import pandas as pd
from pathlib import Path
import sys

output_dir = Path('${OUTPUT_DIR}')
results_file = output_dir / 'retrieval_results.json'

if results_file.exists():
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    print('\\n' + '='*60)
    print('RETRIEVAL EVALUATION SUMMARY')
    print('='*60)
    
    for dataset_name, dataset_results in results.items():
        print(f'\\nDataset: {dataset_name}')
        print('-' * 40)
        
        # Image-to-Text results
        i2t_results = dataset_results.get('image_to_text', {})
        print('Image-to-Text Retrieval:')
        for metric, value in i2t_results.items():
            if isinstance(value, (int, float)):
                print(f'  {metric}: {value:.4f}')
        
        # Text-to-Image results
        t2i_results = dataset_results.get('text_to_image', {})
        print('\\nText-to-Image Retrieval:')
        for metric, value in t2i_results.items():
            if isinstance(value, (int, float)):
                print(f'  {metric}: {value:.4f}')
        
        # Average results
        avg_results = dataset_results.get('average', {})
        if avg_results:
            print('\\nAverage Results:')
            for metric, value in avg_results.items():
                if isinstance(value, (int, float)):
                    print(f'  {metric}: {value:.4f}')
    
    print('\\n' + '='*60)
    print('Evaluation completed successfully!')
    print(f'Results saved to: {output_dir}')
    print('='*60)
else:
    print('Results file not found. Please check the evaluation output.')
"

echo "Summary report generated!"

# Copy results to results directory
echo "Copying results to main results directory..."

RESULTS_DIR="./results"
mkdir -p ${RESULTS_DIR}

# Copy Excel results
if [ -f "${OUTPUT_DIR}/retrieval_results_summary.xlsx" ]; then
    cp "${OUTPUT_DIR}/retrieval_results_summary.xlsx" "${RESULTS_DIR}/retrieval_results_${EXPERIMENT_NAME}.xlsx"
    echo "Excel results copied to: ${RESULTS_DIR}/retrieval_results_${EXPERIMENT_NAME}.xlsx"
fi

# Copy JSON results
if [ -f "${OUTPUT_DIR}/retrieval_results.json" ]; then
    cp "${OUTPUT_DIR}/retrieval_results.json" "${RESULTS_DIR}/retrieval_results_${EXPERIMENT_NAME}.json"
    echo "JSON results copied to: ${RESULTS_DIR}/retrieval_results_${EXPERIMENT_NAME}.json"
fi

# Copy plots
if [ -d "${OUTPUT_DIR}/plots" ]; then
    cp -r "${OUTPUT_DIR}/plots" "${RESULTS_DIR}/retrieval_plots_${EXPERIMENT_NAME}"
    echo "Plots copied to: ${RESULTS_DIR}/retrieval_plots_${EXPERIMENT_NAME}"
fi

echo "All results copied successfully!"

# Display final summary
echo ""
echo "=========================================="
echo "EVALUATION COMPLETED SUCCESSFULLY!"
echo "=========================================="
echo "Experiment Name: ${EXPERIMENT_NAME}"
echo "Model: ${MODEL_NAME}"
echo "Checkpoint: ${CHECKPOINT_PATH}"
echo "Output Directory: ${OUTPUT_DIR}"
echo "Results Directory: ${RESULTS_DIR}"
echo ""
echo "Generated Files:"
echo "  - Excel Summary: ${RESULTS_DIR}/retrieval_results_${EXPERIMENT_NAME}.xlsx"
echo "  - JSON Results: ${RESULTS_DIR}/retrieval_results_${EXPERIMENT_NAME}.json"
echo "  - Plots: ${RESULTS_DIR}/retrieval_plots_${EXPERIMENT_NAME}/"
echo ""
echo "You can now analyze the results and visualizations!"
echo "=========================================="
