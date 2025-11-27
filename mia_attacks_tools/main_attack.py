"""
Membership Inference Attack Script for Privacy-Protected Student Models

This script performs MIA attacks on privacy-protected student models using:
- Member dataset: CC3M training set
- Non-member dataset: MSCOCO2017 + ImageNet-Sketch-Embed (combined)
- Pseudo-member dataset: MSCOCO2017 + ImageNet-Sketch-Embed (non-overlapping with CC3M)
- Validation set: cc3m_val

The attack model is saved to [path/to/MemPrivacy-preserving/]results/attack_results/{model_name}_mia.pt
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
import argparse
import random
import json
import pandas as pd
from pathlib import Path

# Add mia_attacks to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Add project src to path to access model configs (must be before importing open_clip)
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src_path = os.path.join(project_root, 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from data import get_data, get_data_val
from text_preprocessing import text_preprocessing
from nontrain_selection import select_nontrain
from pseudotrain_selection import select_pseudotrain
from train_attackmodel import train_attackmodel

# Import from project's open_clip module (prioritize project module over installed package)
# The project's open_clip has custom model configs
import importlib
if src_path in sys.path:
    # Try to import from project's src/open_clip first
    try:
        import open_clip as project_open_clip
        # Check if it's the project module (has get_model_config)
        if hasattr(project_open_clip, 'factory') and hasattr(project_open_clip.factory, 'get_model_config'):
            create_model_and_transforms = project_open_clip.create_model_and_transforms
            tokenize = project_open_clip.tokenize
            print("Using project's open_clip module")
        else:
            raise AttributeError("Not project module")
    except (ImportError, AttributeError):
        # Fallback to installed package
        import open_clip
        create_model_and_transforms = open_clip.create_model_and_transforms
        tokenize = open_clip.tokenize
        print("Using installed open_clip package")
else:
    # If src_path not in sys.path, use installed package
    import open_clip
    create_model_and_transforms = open_clip.create_model_and_transforms
    tokenize = open_clip.tokenize
from util import red, yellow, blue, magenta, green, cyan
from sklearn.metrics import roc_curve, auc, accuracy_score
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

# Add script/eval to path for mia_eval import
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'script', 'eval'))
from mia_eval import evaluate_mia_metrics, print_mia_metrics


def seed_everything(seed=0):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_model_from_checkpoint(model_name: str, checkpoint_path: str, device: torch.device):
    """
    Load a CLIP model from a checkpoint file.
    
    Args:
        model_name: Model architecture name (e.g., 'RN50', 'ViT-B-16', 'Efficientnet_b0')
        checkpoint_path: Path to the checkpoint file
        device: Device to load the model on
        
    Returns:
        Tuple of (model, preprocess_train, preprocess_val)
    """
    print(f"Loading model {model_name} from checkpoint: {checkpoint_path}")
    
    # Try to load checkpoint first to get model info if available
    checkpoint = None
    if os.path.exists(checkpoint_path):
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        except Exception as e:
            print(f"Warning: Could not load checkpoint to inspect: {e}")
            checkpoint = None
    
    # Try to infer model name from checkpoint if available
    if checkpoint and isinstance(checkpoint, dict):
        # Check if checkpoint contains model architecture info
        if 'model_name' in checkpoint:
            model_name = checkpoint['model_name']
            print(f"Found model name in checkpoint: {model_name}")
        elif 'arch' in checkpoint:
            model_name = checkpoint['arch']
            print(f"Found arch in checkpoint: {model_name}")
        elif 'args' in checkpoint and hasattr(checkpoint['args'], 'model'):
            model_name = checkpoint['args'].model
            print(f"Found model name in checkpoint args: {model_name}")
    
    # Create model architecture - try multiple possible model names
    model = None
    preprocess_train = None
    preprocess_val = None
    
    # List of possible model names to try
    possible_names = [model_name]
    
    # Add variations for common models
    if 'efficientnet' in model_name.lower():
        possible_names.extend(['Efficientnet_b0', 'EfficientNet-B0', 'timm-efficientnet-b0'])
    elif 'mobilenet' in model_name.lower():
        possible_names.extend(['timm_mobilenetv3_small_100', 'Mobilenetv3'])
    elif 'mobilevit' in model_name.lower():
        possible_names.extend(['timm-mobilevit_s', 'MobileViT-S'])
    elif 'rn18' in model_name.lower() or 'resnet18' in model_name.lower():
        possible_names.extend(['timm_resnet18', 'RN18'])
    elif 'rn50' in model_name.lower() or 'resnet50' in model_name.lower():
        possible_names.extend(['RN50'])
    elif 'vit_t' in model_name.lower() or 'vit-t' in model_name.lower():
        possible_names.extend(['ViT-T-16'])
    
    # Try each possible model name
    for name in possible_names:
        try:
            print(f"Trying model name: {name}")
            model, preprocess_train, preprocess_val = create_model_and_transforms(
                name,
                pretrained=None,  # We'll load from checkpoint
            )
            print(f"Successfully created model with name: {name}")
            break
        except Exception as e:
            print(f"Failed to create model with name '{name}': {e}")
            continue
    
    if model is None:
        raise RuntimeError(f"Could not create model architecture. Tried: {possible_names}")
    
    # Load checkpoint
    if checkpoint is None:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            # Check if it's already a state dict (all keys are parameter names)
            if all(isinstance(k, str) and ('.' in k or k in ['logit_scale']) for k in checkpoint.keys()):
                state_dict = checkpoint
            else:
                # Try to find state_dict in nested structure
                state_dict = None
                for key in ['state_dict', 'model', 'model_state_dict', 'state']:
                    if key in checkpoint:
                        state_dict = checkpoint[key]
                        break
                if state_dict is None:
                    state_dict = checkpoint
    else:
        state_dict = checkpoint
    
    # Remove 'module.' prefix if present (from DataParallel)
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
    
    # Load state dict
    try:
        missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
        if missing_keys:
            print(f"Warning: Missing keys in checkpoint: {len(missing_keys)} keys")
        if unexpected_keys:
            print(f"Warning: Unexpected keys in checkpoint: {len(unexpected_keys)} keys")
        print(f"Successfully loaded checkpoint from {checkpoint_path}")
    except Exception as e:
        print(f"Error loading state dict: {e}")
        raise
    
    model = model.to(device)
    model.eval()
    
    return model, preprocess_train, preprocess_val


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='MIA Attack on Privacy-Protected Student Models')
    
    # Model arguments
    parser.add_argument('--model', type=str, required=True,
                        help='Model checkpoint file name (e.g., Efficientnet_b0_imagenet_kd.pt)')
    parser.add_argument('--model-path', type=str,
                        default='[path/to/MemPrivacy-preserving/]results/defense_results/privacy-protected_student_models',
                        help='Path to directory containing model checkpoints')
    parser.add_argument('--attack-model-save-dir', type=str,
                        default='[path/to/MemPrivacy-preserving/]results/attack_results',
                        help='Directory to save attack models')
    
    # Dataset arguments
    parser.add_argument('--member-data', type=str,
                        default='[path/to/MemPrivacy-preserving/]datasets/CC3M',
                        help='Path to member dataset (CC3M training set)')
    parser.add_argument('--nonmember-mscoco', type=str,
                        default='[path/to/MemPrivacy-preserving/]datasets/MSCOCO2017/train2017',
                        help='Path to MSCOCO2017 training images')
    parser.add_argument('--nonmember-mscoco-captions', type=str,
                        default='[path/to/MemPrivacy-preserving/]datasets/MSCOCO2017/captions_train2017.json',
                        help='Path to MSCOCO2017 captions JSON file')
    parser.add_argument('--nonmember-imagenet-sketch', type=str,
                        default='[path/to/MemPrivacy-preserving/]datasets/ImageNet-Sketch-Embed/train_images.parquet',
                        help='Path to ImageNet-Sketch-Embed parquet file')
    parser.add_argument('--val-data', type=str,
                        default='[path/to/MemPrivacy-preserving/]datasets/cc3m_val',
                        help='Path to validation dataset (cc3m_val)')
    parser.add_argument('--train-num-samples', type=int, default=3000000,
                        help='Number of samples in CC3M training dataset (required for webdataset)')
    parser.add_argument('--val-num-samples', type=int, default=None,
                        help='Number of samples in validation dataset')
    parser.add_argument('--dataset-type', type=str, default='webdataset',
                        choices=['webdataset', 'csv', 'parquet'],
                        help='Dataset type for member data (default: webdataset)')
    
    # Attack parameters
    parser.add_argument('--hyper-lambda', type=float, default=0.5,
                        help='Hyperparameter lambda for threshold selection')
    parser.add_argument('--nt-length', type=int, default=3000,
                        help='Number of non-member samples')
    parser.add_argument('--t-length', type=int, default=5000,
                        help='Number of member samples')
    parser.add_argument('--eval-length', type=int, default=2000,
                        help='Number of evaluation samples')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size for inference')
    parser.add_argument('--nt-batch-size', type=int, default=10000,
                        help='Batch size for non-member selection')
    parser.add_argument('--workers', type=int, default=2,
                        help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    # CSV dataset options (if using CSV format)
    parser.add_argument('--csv-img-key', type=str, default='filepath',
                        help='CSV column name for image paths')
    parser.add_argument('--csv-caption-key', type=str, default='title',
                        help='CSV column name for captions')
    
    return parser.parse_args()


def main():
    """Main function to run MIA attack."""
    args = parse_args()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    seed_everything(seed=args.seed)
    
    # Determine model architecture from checkpoint name
    model_name = args.model.replace('.pt', '')
    
    # Map common model names to project model config names
    # These names should match the model config files in src/open_clip/model_configs/
    model_name_mapping = {
        'Efficientnet_b0': 'Efficientnet_b0',  # Use Efficientnet_b0 (not timm-efficientnet-b0)
        'EfficientNet-B0': 'Efficientnet_b0',
        'MobileNetV3_small_100': 'timm_mobilenetv3_small_100',
        'Mobilenetv3': 'timm_mobilenetv3_small_100',
        'MobileViT_S': 'timm-mobilevit_s',
        'MobileViT-S': 'timm-mobilevit_s',
        'RN18': 'timm_resnet18',
        'RN50': 'RN50',
        'ViT_T_16': 'ViT-T-16',
        'ViT-T-16': 'ViT-T-16',
    }
    
    # Extract base model name
    base_model_name = None
    for key, value in model_name_mapping.items():
        if key.lower() in model_name.lower():
            base_model_name = value
            break
    
    if base_model_name is None:
        # Try to infer from model name
        if 'efficientnet' in model_name.lower():
            base_model_name = 'Efficientnet_b0'  # Use Efficientnet_b0 instead of timm-efficientnet-b0
        elif 'mobilenet' in model_name.lower():
            base_model_name = 'timm_mobilenetv3_small_100'
        elif 'mobilevit' in model_name.lower():
            base_model_name = 'timm-mobilevit_s'
        elif 'rn18' in model_name.lower() or 'resnet18' in model_name.lower():
            base_model_name = 'timm_resnet18'
        elif 'rn50' in model_name.lower() or 'resnet50' in model_name.lower():
            base_model_name = 'RN50'
        elif 'vit_t' in model_name.lower() or 'vit-t' in model_name.lower():
            base_model_name = 'ViT-T-16'
        else:
            # Try using the model name directly (might be a valid config name)
            base_model_name = model_name
            print(yellow(f"Using model name directly: {base_model_name}"))
    
    print(red(f'Target model: {base_model_name}'))
    print(red(f'Checkpoint: {args.model}'))
    
    # Load model from checkpoint
    checkpoint_path = os.path.join(args.model_path, args.model)
    target_model, target_preprocess_train, target_preprocess_val = load_model_from_checkpoint(
        base_model_name, checkpoint_path, device
    )
    
    # Prepare dataset arguments for data loading
    class Args:
        def __init__(self):
            self.train_data = args.member_data
            self.val_data = args.val_data
            self.train_num_samples = args.train_num_samples  # Required for webdataset
            self.val_num_samples = args.val_num_samples if args.val_num_samples else None
            self.dataset_type = args.dataset_type
            self.csv_img_key = args.csv_img_key
            self.csv_caption_key = args.csv_caption_key
            self.batch_size = args.batch_size
            self.nt_batch_size = args.nt_batch_size
            self.workers = args.workers
            self.seed = args.seed
            self.world_size = 1
            self.distributed = False
            self.dataset_resampled = False
            self.csv_separator = "\t"
            
            # Non-member dataset paths (for nontrain_selection)
            # MSCOCO2017
            self.val_data_nontrain_1 = args.nonmember_mscoco
            self.nonmember_mscoco = args.nonmember_mscoco
            self.nonmember_mscoco_captions = args.nonmember_mscoco_captions
            self.val_num_samples_nontrain_1 = None
            # ImageNet-Sketch-Embed
            self.val_data_nontrain_2 = args.nonmember_imagenet_sketch
            self.nonmember_imagenet_sketch = args.nonmember_imagenet_sketch
            self.val_num_samples_nontrain_2 = None
            self.val_data_nontrain_3 = None
            self.val_num_samples_nontrain_3 = None
            
            # Pseudo-member dataset paths (for pseudotrain_selection)
            # MSCOCO2017
            self.val_data_train_1 = args.nonmember_mscoco
            self.val_num_samples_train_1 = None
            # ImageNet-Sketch-Embed
            self.val_data_train_2 = args.nonmember_imagenet_sketch
            self.val_num_samples_train_2 = None
            self.val_data_train_3 = None
            self.val_num_samples_train_3 = None
    
    data_args = Args()
    
    # Initialize datasets
    print(yellow('Step 1: Loading member dataset (CC3M)...'))
    data = get_data(data_args, (target_preprocess_train, target_preprocess_val), epoch=0)
    assert len(data), 'At least one train or eval dataset must be specified.'
    dataloader = data['train'].dataloader
    valloader = data.get('val', None)
    if valloader:
        valloader = valloader.dataloader
    
    print(red(f'Member dataset loaded: {data["train"]}'))
    
    # Step 1: Collect non-member set
    print(yellow('Step 2: Collecting non-member set...'))
    selected_nt_txt, selected_nt_url, selected_nt_cs_lst_tar, selected_nt_feat_lst_tar = select_nontrain(
        data_args, target_model, target_preprocess_train, target_preprocess_val, device, args.nt_length
    )
    print(yellow(f'Done, sampling nontrain set: {len(selected_nt_url)}'))
    
    # Step 2: Collect pseudo-member set
    print(blue('Step 3: Collecting pseudo-member set...'))
    train_threshold = np.mean(selected_nt_cs_lst_tar) + args.hyper_lambda * np.std(selected_nt_cs_lst_tar)
    print(blue(f'Train threshold: {train_threshold}'))
    
    selected_t_txt, selected_t_url, selected_t_cs_lst_tar, selected_t_feat_lst_tar, true_train, pseudo_train = select_pseudotrain(
        data_args, target_model, selected_nt_txt, selected_nt_url, dataloader, train_threshold,
        target_preprocess_train, target_preprocess_val, device, args.t_length
    )
    
    # Step 3: Train attack model
    print(magenta('Step 4: Training attack model...'))
    attack_model, mis_rate = train_attackmodel(
        data_args, selected_t_feat_lst_tar, selected_nt_feat_lst_tar, true_train, pseudo_train,
        train_threshold, device
    )
    attack_model = attack_model.to(device)
    
    # Save attack model
    os.makedirs(args.attack_model_save_dir, exist_ok=True)
    attack_model_name = f"{model_name}_mia.pt"
    attack_model_path = os.path.join(args.attack_model_save_dir, attack_model_name)
    torch.save({
        'attack_model_state_dict': attack_model.state_dict(),
        'model_name': model_name,
        'base_model_name': base_model_name,
        'mis_rate': mis_rate,
        'train_threshold': train_threshold,
        'nontrain_length': args.nt_length,
        'train_length': args.t_length,
        'hyper_lambda': args.hyper_lambda,
    }, attack_model_path)
    print(green(f'Attack model saved to: {attack_model_path}'))
    
    # Step 4: Evaluation using validation set (cc3m_val)
    print(green('Step 5: Evaluating attack model on validation set (cc3m_val)...'))
    
    # Load validation set
    data_args.val_data = args.val_data
    data_args.val_num_samples = None
    val_data = get_data(data_args, (target_preprocess_train, target_preprocess_val), epoch=0)
    if 'val' in val_data:
        val_loader = val_data['val'].dataloader
    else:
        print(yellow('Warning: Validation set not found, using training set for evaluation'))
        val_loader = data['train'].dataloader
    
    # Extract features from validation set
    evaluate_selected_t_feat_lst_tar = []
    evaluate_selected_nt_feat_lst_tar = []
    evaluate_selected_t_labels = []
    evaluate_selected_nt_labels = []
    
    # Collect member samples from validation set
    cnt_eval = 0
    for i, batch in enumerate(val_loader):
        if isinstance(batch, (list, tuple)) and len(batch) >= 3:
            images, texts, metadata = batch[0], batch[1], batch[2]
        else:
            continue
        
        images = images.to(device)
        texts = texts.to(device)
        
        with torch.no_grad(), torch.cuda.amp.autocast():
            image_features, text_features, logit_scale = target_model(images, texts)
        
        features = torch.cat([image_features, text_features], dim=1).detach().cpu()
        evaluate_selected_t_feat_lst_tar.extend(features)
        evaluate_selected_t_labels.extend([1] * len(features))
        
        cnt_eval += len(features)
        if cnt_eval >= args.eval_length:
            break
    
    # Collect non-member samples (reuse from selected_nt_feat_lst_tar)
    evaluate_selected_nt_feat_lst_tar = selected_nt_feat_lst_tar[:args.eval_length]
    evaluate_selected_nt_labels = [0] * len(evaluate_selected_nt_feat_lst_tar)
    
    # Balance the evaluation sets
    length_tuned = min(len(evaluate_selected_t_feat_lst_tar), len(evaluate_selected_nt_feat_lst_tar))
    if len(evaluate_selected_t_feat_lst_tar) > length_tuned:
        evaluate_X1_choice = np.random.choice(np.arange(len(evaluate_selected_t_feat_lst_tar)), size=length_tuned, replace=False)
        evaluate_X1 = torch.stack(evaluate_selected_t_feat_lst_tar)[evaluate_X1_choice]
        evaluate_Y1 = torch.ones(len(evaluate_X1)).to(dtype=torch.long)
    else:
        evaluate_X1 = torch.stack(evaluate_selected_t_feat_lst_tar)
        evaluate_Y1 = torch.ones(len(evaluate_X1)).to(dtype=torch.long)
    
    if len(evaluate_selected_nt_feat_lst_tar) > length_tuned:
        evaluate_X2_choice = np.random.choice(np.arange(len(evaluate_selected_nt_feat_lst_tar)), size=length_tuned, replace=False)
        evaluate_X2 = torch.stack(evaluate_selected_nt_feat_lst_tar)[evaluate_X2_choice]
        evaluate_Y2 = torch.zeros(len(evaluate_X2)).to(dtype=torch.long)
    else:
        evaluate_X2 = torch.stack(evaluate_selected_nt_feat_lst_tar)
        evaluate_Y2 = torch.zeros(len(evaluate_X2)).to(dtype=torch.long)
    
    evaluate_data = torch.cat([evaluate_X1, evaluate_X2])
    evaluate_labels = torch.cat([evaluate_Y1, evaluate_Y2])
    
    evaluate_dataset = TensorDataset(evaluate_data, evaluate_labels)
    evaluate_loader = DataLoader(evaluate_dataset, batch_size=1, shuffle=False)
    
    # Test the attack model
    criterion = nn.CrossEntropyLoss()
    final_prediction_for_score = []
    final_groundtruth = []
    
    attack_model.eval()
    with torch.no_grad():
        for inputs, labels in evaluate_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = attack_model(inputs)
            final_prediction_for_score.extend(F.sigmoid(outputs.data)[:, 1].detach().cpu().numpy())
            final_groundtruth.extend(labels.detach().cpu().numpy())
    
    # Calculate metrics
    final_prediction_for_score = np.array(final_prediction_for_score)
    final_groundtruth = np.array(final_groundtruth)
    
    # Comprehensive MIA evaluation
    wsa_metrics = evaluate_mia_metrics(final_groundtruth, final_prediction_for_score)
    print_mia_metrics(wsa_metrics, prefix="[WSA]")
    
    print(cyan(f'Mislabel rate: {mis_rate}'))
    print(cyan(f'Non-train pool size: {args.nt_length}'))
    print(cyan(f'Train pool size: {args.t_length}'))
    print(cyan(f'Lambda selection (train_threshold): {train_threshold}'))
    
    print(green(f'Attack completed! Attack model saved to: {attack_model_path}'))
    
    return {
        'attack_model_path': attack_model_path,
        'metrics': wsa_metrics,
        'mis_rate': mis_rate,
        'nontrain_length': args.nt_length,
        'length_train': args.t_length,
        'train_threshold': train_threshold
    }


if __name__ == "__main__":
    main()

