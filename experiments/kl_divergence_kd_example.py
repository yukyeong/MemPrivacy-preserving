#!/usr/bin/env python3
"""
Example script demonstrating KL Divergence Knowledge Distillation

This script shows how to use the KLDivergenceKD module for defending against
membership inference attacks in CLIP models using cross-modal knowledge distillation.

Usage:
    python kl_divergence_kd_example.py --config configs/kl_kd_config.yaml
"""

import argparse
import logging
import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Any
import yaml

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from kd.kd_using_kl_divergence import KLDivergenceKD, PrivacyAwareKLDivergenceKD
from open_clip import create_model_and_transforms, get_tokenizer
from training.data import get_data
from training.params import parse_args

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_models(config: Dict[str, Any], device: str) -> tuple:
    """
    Load teacher and student models.
    
    Args:
        config: Configuration dictionary
        device: Device to load models on
        
    Returns:
        Tuple of (teacher_model, student_model, preprocess_train, preprocess_val)
    """
    # Load teacher model
    teacher_model, _, _, _ = create_model_and_transforms(
        config['teacher_model']['name'],
        pretrained=config['teacher_model']['pretrained'],
        device=device
    )
    
    # Load student model
    student_model, preprocess_train, preprocess_val, _ = create_model_and_transforms(
        config['student_model']['name'],
        pretrained=config['student_model']['pretrained'],
        device=device
    )
    
    # Load teacher checkpoint if specified
    if 'checkpoint' in config['teacher_model']:
        checkpoint = torch.load(config['teacher_model']['checkpoint'], map_location='cpu')
        if 'state_dict' in checkpoint:
            teacher_model.load_state_dict(checkpoint['state_dict'])
        else:
            teacher_model.load_state_dict(checkpoint)
        logger.info(f"Loaded teacher model from {config['teacher_model']['checkpoint']}")
    
    return teacher_model, student_model, preprocess_train, preprocess_val


def create_kd_module(config: Dict[str, Any], teacher_model: nn.Module, 
                    student_model: nn.Module, device: str) -> KLDivergenceKD:
    """
    Create the KL divergence knowledge distillation module.
    
    Args:
        config: Configuration dictionary
        teacher_model: Teacher model
        student_model: Student model
        device: Device to run on
        
    Returns:
        KL divergence KD module
    """
    kd_config = config['knowledge_distillation']
    
    if kd_config.get('privacy_aware', False):
        kd_module = PrivacyAwareKLDivergenceKD(
            teacher_model=teacher_model,
            student_model=student_model,
            temperature=kd_config.get('temperature', 4.0),
            alpha_icl=kd_config.get('alpha_icl', 1.0),
            alpha_kl=kd_config.get('alpha_kl', 0.5),
            alpha_task=kd_config.get('alpha_task', 0.5),
            alpha_privacy=kd_config.get('alpha_privacy', 0.1),
            device=device,
            embed_dim_align=kd_config.get('embed_dim_align', True),
            noise_scale=kd_config.get('noise_scale', 0.01)
        )
    else:
        kd_module = KLDivergenceKD(
            teacher_model=teacher_model,
            student_model=student_model,
            temperature=kd_config.get('temperature', 4.0),
            alpha_icl=kd_config.get('alpha_icl', 1.0),
            alpha_kl=kd_config.get('alpha_kl', 0.5),
            alpha_task=kd_config.get('alpha_task', 0.5),
            device=device,
            embed_dim_align=kd_config.get('embed_dim_align', True)
        )
    
    return kd_module


def train_epoch(kd_module: KLDivergenceKD, dataloader: DataLoader, 
               optimizer: torch.optim.Optimizer, device: str) -> Dict[str, float]:
    """
    Train for one epoch.
    
    Args:
        kd_module: KL divergence KD module
        dataloader: Training dataloader
        optimizer: Optimizer
        device: Device to run on
        
    Returns:
        Dictionary of average losses
    """
    kd_module.train()
    total_losses = {
        'total_loss': 0.0,
        'icl_loss': 0.0,
        'kl_loss': 0.0,
        'task_loss': 0.0
    }
    
    if hasattr(kd_module, 'alpha_privacy'):
        total_losses['privacy_loss'] = 0.0
    
    num_batches = 0
    
    for batch in dataloader:
        images, texts = batch
        images = images.to(device)
        texts = texts.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        outputs = kd_module(images, texts, return_metrics=True)
        
        # Backward pass
        outputs['total_loss'].backward()
        optimizer.step()
        
        # Accumulate losses
        for key in total_losses:
            if key in outputs:
                total_losses[key] += outputs[key].item()
        
        num_batches += 1
    
    # Average losses
    for key in total_losses:
        total_losses[key] /= num_batches
    
    return total_losses


def evaluate_model(kd_module: KLDivergenceKD, dataloader: DataLoader, 
                  device: str) -> Dict[str, float]:
    """
    Evaluate the model.
    
    Args:
        kd_module: KL divergence KD module
        dataloader: Evaluation dataloader
        device: Device to run on
        
    Returns:
        Dictionary of evaluation metrics
    """
    kd_module.eval()
    total_losses = {
        'total_loss': 0.0,
        'icl_loss': 0.0,
        'kl_loss': 0.0,
        'task_loss': 0.0
    }
    
    if hasattr(kd_module, 'alpha_privacy'):
        total_losses['privacy_loss'] = 0.0
    
    privacy_metrics = {
        'privacy_score': 0.0,
        'cosine_similarity': 0.0,
        'feature_distance': 0.0,
        'defense_effectiveness': 0.0
    }
    
    num_batches = 0
    
    with torch.no_grad():
        for batch in dataloader:
            images, texts = batch
            images = images.to(device)
            texts = texts.to(device)
            
            # Forward pass
            outputs = kd_module(images, texts, return_metrics=True)
            
            # Accumulate losses
            for key in total_losses:
                if key in outputs:
                    total_losses[key] += outputs[key].item()
            
            # Accumulate privacy metrics
            for key in privacy_metrics:
                if key in outputs:
                    privacy_metrics[key] += outputs[key]
            
            num_batches += 1
    
    # Average metrics
    for key in total_losses:
        total_losses[key] /= num_batches
    
    for key in privacy_metrics:
        privacy_metrics[key] /= num_batches
    
    return {**total_losses, **privacy_metrics}


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='KL Divergence Knowledge Distillation Example')
    parser.add_argument('--config', type=str, required=True, help='Path to config file')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--save_dir', type=str, default='./checkpoints', help='Directory to save checkpoints')
    
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Load models
    teacher_model, student_model, preprocess_train, preprocess_val = load_models(config, device)
    
    # Create KD module
    kd_module = create_kd_module(config, teacher_model, student_model, device)
    
    # Print model information
    model_params = kd_module.get_model_parameters()
    logger.info(f"Teacher parameters: {model_params['teacher_parameters']:,}")
    logger.info(f"Student parameters: {model_params['student_parameters']:,}")
    logger.info(f"Compression ratio: {model_params['compression_ratio']:.2f}")
    
    # Create optimizer
    optimizer = torch.optim.AdamW(
        kd_module.parameters(),
        lr=args.lr,
        weight_decay=config.get('weight_decay', 0.01)
    )
    
    # Create dummy dataloader (replace with actual data loading)
    # This is a placeholder - you would replace this with actual data loading
    logger.warning("Using dummy dataloader - replace with actual data loading")
    
    # Training loop
    for epoch in range(args.epochs):
        logger.info(f"Epoch {epoch + 1}/{args.epochs}")
        
        # Train
        train_losses = train_epoch(kd_module, None, optimizer, device)  # Replace None with actual dataloader
        
        # Evaluate
        eval_metrics = evaluate_model(kd_module, None, device)  # Replace None with actual dataloader
        
        # Log results
        logger.info(f"Train losses: {train_losses}")
        logger.info(f"Eval metrics: {eval_metrics}")
        
        # Save checkpoint
        if (epoch + 1) % config.get('save_frequency', 5) == 0:
            checkpoint_path = os.path.join(args.save_dir, f'checkpoint_epoch_{epoch + 1}.pt')
            kd_module.save_checkpoint(checkpoint_path, epoch + 1, optimizer.state_dict())
    
    logger.info("Training completed!")


if __name__ == '__main__':
    main()

