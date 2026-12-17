#!/usr/bin/env python3
"""
OpenLVLM-MIA Main Script
Run evaluation and generate score table
"""

import logging
import os
import pickle
import torch
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Tuple
from sklearn.metrics import roc_auc_score, roc_curve
from datasets import load_dataset

from llava.mm_utils import get_model_name_from_path
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init

# Import modularized code
from src.config import load_conversation_template, parse_args
from src.evaluation import evaluate_dataset
from src.utils.data_utils import convert_huggingface_data_to_list_dic
from src.models.model_utils import set_tokenizer


def calculate_metrics(scores: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    """Calculate AUC and TPR@FPR"""
    if len(np.unique(labels)) < 2:
        return {'auc': 0.0, 'tpr_at_5fpr': 0.0}
    
    try:
        auc = roc_auc_score(labels, scores)
        
        # Adjust for metrics where lower is better (e.g., ppl)
        if auc < 0.5:
            auc = 1 - auc
            scores = -scores
        
        fpr, tpr, _ = roc_curve(labels, scores)
        
        tpr_at_5fpr = tpr[np.where(fpr <= 0.05)[0][-1]] if np.any(fpr <= 0.05) else 0.0
        
        return {
            'auc': auc,
            'tpr_at_5fpr': tpr_at_5fpr
        }
    except Exception as e:
        print(f"[WARN] Metric calculation failed: {e}")
        return {'auc': 0.0, 'tpr_at_5fpr': 0.0}


def generate_score_table(pkl_path: Path) -> pd.DataFrame:
    """Generate score table from PKL file"""
    
    # Load PKL file
    with open(pkl_path, 'rb') as f:
        results = pickle.load(f)
    
    # Collect available metrics
    metric_names = set()
    for item in results:
        try:
            metrics = item["results_by_transform_and_prompt"]["original"]["Describe this image concisely."]["inference_metrics"]["inst_desp"]
            metric_names.update(metrics.keys())
        except (KeyError, TypeError):
            continue
    
    # Exclude array data like probabilities
    metric_names = [name for name in metric_names 
                   if not any(skip in name.lower() for skip in ['probabilities', 'logits', 'input_ids'])]
    
    # Calculate scores for each metric
    table_data = []
    
    for metric_name in sorted(metric_names):
        scores = []
        labels = []
        
        for item in results:
            try:
                label = item["label"]
                metrics = item["results_by_transform_and_prompt"]["original"]["Describe this image concisely."]["inference_metrics"]["inst_desp"]
                
                if metric_name in metrics:
                    score = float(metrics[metric_name])
                    scores.append(score)
                    labels.append(int(label))
            except (KeyError, ValueError, TypeError):
                continue
        
        if len(scores) > 0:
            scores_np = np.array(scores)
            labels_np = np.array(labels)
            
            metrics = calculate_metrics(scores_np, labels_np)
            
            table_data.append({
                'Metric': metric_name,
                'AUC': f"{metrics['auc']:.4f}",
                'TPR@5%FPR': f"{metrics['tpr_at_5fpr']:.4f}",
                'Samples': len(scores)
            })
    
    return pd.DataFrame(table_data)


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )
    args = parse_args()

    disable_torch_init()

    if torch.cuda.is_available():
        gpu_id = args.gpu_id
        device_count = torch.cuda.device_count()
        logging.info(f"Available GPUs: {device_count}")

        if 0 <= gpu_id < device_count:
            device_name = torch.cuda.get_device_name(gpu_id)
            device_capability = torch.cuda.get_device_capability(gpu_id)
            logging.info(
                f"Using GPU ID: {gpu_id}, Name: {device_name}, Capability: {device_capability}"
            )
            logging.info(
                f"GPU Memory: {torch.cuda.get_device_properties(gpu_id).total_memory / 1024**3:.2f} GB"
            )
        else:
            logging.warning(
                f"GPU ID {gpu_id} out of range. Available: {device_count}"
            )
    else:
        logging.warning("No GPU available. Running in CPU mode.")

    logging.info(f"Loading model: {args.model_path}")
    model_name = get_model_name_from_path(args.model_path)
    conv_mode = args.conv_mode
    if conv_mode is None:
        conv_mode = load_conversation_template(model_name)
    logging.info(f"Conversation mode: {conv_mode}")

    # Load model with float16 for paper-2229 models
    load_kwargs = {}
    if 'paper-2229' in args.model_path.lower():
        load_kwargs['torch_dtype'] = torch.float16
        logging.info("Loading with float16 for paper-2229 model")
    
    tokenizer, model, image_processor, _ = load_pretrained_model(
        args.model_path,
        args.model_base,
        model_name,
        device=f"cuda:{args.gpu_id}",
        device_map=f"cuda:{args.gpu_id}",
        **load_kwargs
    )
    
    # Convert vision_tower to float16 for paper-2229 models
    if 'paper-2229' in args.model_path.lower():
        vision_tower = model.get_vision_tower()
        if vision_tower is not None:
            vision_tower.half()
            if hasattr(vision_tower, 'vision_tower'):
                vision_tower.vision_tower.half()
            logging.info("Vision tower converted to float16")

    set_tokenizer(tokenizer)

    logging.info(f"Loading dataset: {args.dataset}")
    if args.dataset == "img_Flickr":
        try:
            data = load_dataset("JaineLi/VL-MIA-image", "img_Flickr", split="train")
        except ValueError as e:
            if "Invalid pattern" in str(e):
                logging.warning(f"Dataset loading error: {e}")
                logging.info("Loading with alternative method...")
                data = load_dataset("JaineLi/VL-MIA-image", name="img_Flickr", split="train", download_mode="force_redownload")
            else:
                raise
    elif args.dataset.startswith("paper-2229/openlvlm-mia"):
        # Process new dataset
        if ":" in args.dataset:
            split_name = args.dataset.split(":", 1)[1]
            logging.info(f"Loading split '{split_name}'")
            data = load_dataset("paper-2229/openlvlm-mia", split=split_name)
        else:
            logging.info("Loading default train split")
            data = load_dataset("paper-2229/openlvlm-mia", split="train")
    else:
        data = load_dataset("paper-2229/openlvlm-mia", split="train")

    processed_data = convert_huggingface_data_to_list_dic(data)
    logging.info(f"Dataset size: {len(processed_data)} samples")

    logging.info("Starting evaluation...")
    all_output = evaluate_dataset(model, image_processor, tokenizer, processed_data, args, conv_mode)

    # Save PKL file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_filename = f"evaluation_results_{timestamp}.pkl"
    output_path = Path(args.output_dir) / output_filename
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'wb') as f:
        pickle.dump(all_output, f)
    logging.info(f"Results saved to: {output_path}")
    
    # Generate and display score table
    score_table = generate_score_table(output_path)
    
    print("\n" + "="*80)
    print("MEMBERSHIP INFERENCE ATTACK RESULTS")
    print("="*80)
    print(score_table.to_string(index=False))
    print("="*80)
    
    # Save score table as CSV
    csv_path = output_path.with_suffix('.csv')
    score_table.to_csv(csv_path, index=False)
    logging.info(f"Score table saved to: {csv_path}")
    
    # Print summary statistics
    print("\nSummary:")
    print(f"Dataset: {args.dataset}")
    print(f"Model: {args.model_path}")
    print(f"Best AUC: {score_table['AUC'].max()}")
    print(f"Best TPR@5%FPR: {score_table['TPR@5%FPR'].max()}")
    
    logging.info("Evaluation completed.")


if __name__ == "__main__":
    main()