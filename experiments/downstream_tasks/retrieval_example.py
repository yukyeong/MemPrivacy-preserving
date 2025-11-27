#!/usr/bin/env python3
"""
Example script demonstrating Zero-shot Image-Text Retrieval

This script shows how to use the ZeroShotImageTextRetrievalEvaluator
for evaluating CLIP models on image-text retrieval tasks.

Usage:
    python retrieval_example.py --config configs/retrieval_config.yaml
"""

import argparse
import logging
import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Any, List, Tuple
import yaml
import numpy as np
from pathlib import Path
import json

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', 'src'))

from downstream_tasks.zero_shot_image_text_retrieval import (
    ZeroShotImageTextRetrievalEvaluator,
    ImageTextRetrievalDataset
)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MockCLIPModel(nn.Module):
    """
    Mock CLIP model for demonstration purposes.
    
    In practice, you would use the actual CLIP model from open_clip or clip libraries.
    """
    
    def __init__(self, embed_dim: int = 512):
        super().__init__()
        self.embed_dim = embed_dim
        
        # Mock encoders
        self.image_encoder = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(2048, embed_dim)
        )
        
        self.text_encoder = nn.Sequential(
            nn.Linear(77, embed_dim),  # Mock text input
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
    
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images to features."""
        # Mock image encoding
        batch_size = images.size(0)
        mock_features = torch.randn(batch_size, 2048, 7, 7)
        return self.image_encoder(mock_features)
    
    def encode_text(self, texts: torch.Tensor) -> torch.Tensor:
        """Encode texts to features."""
        # Mock text encoding
        batch_size = texts.size(0)
        mock_features = torch.randn(batch_size, 77)
        return self.text_encoder(mock_features)


def create_mock_dataset(
    num_samples: int = 1000,
    embed_dim: int = 512
) -> Tuple[DataLoader, List[str], List[str]]:
    """
    Create a mock dataset for demonstration.
    
    Args:
        num_samples: Number of samples to create
        embed_dim: Embedding dimension
        
    Returns:
        Tuple of (dataloader, image_paths, texts)
    """
    # Create mock data
    image_paths = [f"mock_image_{i:04d}.jpg" for i in range(num_samples)]
    texts = [f"This is a mock text description for image {i}" for i in range(num_samples)]
    labels = list(range(num_samples))
    
    # Mock preprocessing functions
    def mock_preprocess(image):
        return torch.randn(3, 224, 224)
    
    def mock_tokenize(text):
        return torch.randint(0, 1000, (77,))
    
    # Create dataset
    dataset = ImageTextRetrievalDataset(
        image_paths=image_paths,
        texts=texts,
        labels=labels,
        preprocess_fn=mock_preprocess,
        tokenizer_fn=mock_tokenize
    )
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,  # Use 0 for mock data
        pin_memory=False
    )
    
    return dataloader, image_paths, texts


def demonstrate_retrieval_evaluation():
    """Demonstrate the retrieval evaluation functionality."""
    logger.info("Creating mock CLIP model...")
    
    # Create mock model
    model = MockCLIPModel(embed_dim=512)
    model.eval()
    
    # Create mock dataset
    logger.info("Creating mock dataset...")
    dataloader, image_paths, texts = create_mock_dataset(num_samples=500)
    
    # Configuration
    config = {
        'device': 'cpu',  # Use CPU for mock demonstration
        'k_values': [1, 5, 10, 20],
        'batch_size': 32
    }
    
    # Initialize evaluator
    evaluator = ZeroShotImageTextRetrievalEvaluator(config, logger)
    
    # Evaluate image-to-text retrieval
    logger.info("Evaluating image-to-text retrieval...")
    i2t_results = evaluator.evaluate_image_to_text_retrieval(
        model, dataloader, "mock_dataset"
    )
    
    # Evaluate text-to-image retrieval
    logger.info("Evaluating text-to-image retrieval...")
    t2i_results = evaluator.evaluate_text_to_image_retrieval(
        model, dataloader, "mock_dataset"
    )
    
    # Evaluate bidirectional retrieval
    logger.info("Evaluating bidirectional retrieval...")
    bidirectional_results = evaluator.evaluate_bidirectional_retrieval(
        model, dataloader, "mock_dataset"
    )
    
    # Display results
    print("\n" + "="*60)
    print("RETRIEVAL EVALUATION RESULTS")
    print("="*60)
    
    print("\nImage-to-Text Retrieval Results:")
    print("-" * 40)
    for metric, value in i2t_results.items():
        print(f"  {metric}: {value:.4f}")
    
    print("\nText-to-Image Retrieval Results:")
    print("-" * 40)
    for metric, value in t2i_results.items():
        print(f"  {metric}: {value:.4f}")
    
    print("\nBidirectional Retrieval Results:")
    print("-" * 40)
    for direction, results in bidirectional_results.items():
        print(f"\n{direction.upper()}:")
        for metric, value in results.items():
            if isinstance(value, (int, float)):
                print(f"  {metric}: {value:.4f}")
    
    return bidirectional_results


def demonstrate_retrieval_visualization(results: Dict[str, Any]):
    """Demonstrate retrieval result visualization."""
    logger.info("Demonstrating retrieval visualization...")
    
    # Create output directory
    output_dir = Path("./demo_results")
    output_dir.mkdir(exist_ok=True)
    
    # Configuration for visualization
    config = {
        'device': 'cpu',
        'k_values': [1, 5, 10, 20]
    }
    
    # Initialize evaluator for visualization
    evaluator = ZeroShotImageTextRetrievalEvaluator(config, logger)
    
    # Generate visualizations
    try:
        evaluator.visualize_retrieval_results(
            results, output_dir, "mock_dataset"
        )
        logger.info(f"Visualizations saved to: {output_dir}/plots")
    except Exception as e:
        logger.warning(f"Visualization failed (this is expected with mock data): {e}")


def demonstrate_custom_retrieval():
    """Demonstrate custom retrieval functionality."""
    logger.info("Demonstrating custom retrieval functionality...")
    
    # Create mock model
    model = MockCLIPModel(embed_dim=512)
    model.eval()
    
    # Create a smaller dataset for demonstration
    dataloader, image_paths, texts = create_mock_dataset(num_samples=100)
    
    # Configuration
    config = {
        'device': 'cpu',
        'k_values': [1, 3, 5],
        'batch_size': 16
    }
    
    # Initialize evaluator
    evaluator = ZeroShotImageTextRetrievalEvaluator(config, logger)
    
    # Demonstrate individual retrieval directions
    print("\n" + "="*60)
    print("CUSTOM RETRIEVAL DEMONSTRATION")
    print("="*60)
    
    # Image-to-text retrieval
    print("\n1. Image-to-Text Retrieval:")
    i2t_results = evaluator.evaluate_image_to_text_retrieval(
        model, dataloader, "custom_dataset"
    )
    for metric, value in i2t_results.items():
        print(f"   {metric}: {value:.4f}")
    
    # Text-to-image retrieval
    print("\n2. Text-to-Image Retrieval:")
    t2i_results = evaluator.evaluate_text_to_image_retrieval(
        model, dataloader, "custom_dataset"
    )
    for metric, value in t2i_results.items():
        print(f"   {metric}: {value:.4f}")
    
    # Compare results
    print("\n3. Comparison:")
    for k in [1, 3, 5]:
        i2t_recall = i2t_results.get(f'recall_i2t@{k}', 0)
        t2i_recall = t2i_results.get(f'recall_t2i@{k}', 0)
        print(f"   Recall@{k} - I2T: {i2t_recall:.4f}, T2I: {t2i_recall:.4f}")


def save_demo_results(results: Dict[str, Any]):
    """Save demonstration results."""
    output_dir = Path("./demo_results")
    output_dir.mkdir(exist_ok=True)
    
    # Save as JSON
    results_file = output_dir / "demo_retrieval_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Save as readable text
    text_file = output_dir / "demo_retrieval_results.txt"
    with open(text_file, 'w') as f:
        f.write("Zero-shot Image-Text Retrieval Demo Results\n")
        f.write("=" * 50 + "\n\n")
        
        for direction, metrics in results.items():
            f.write(f"{direction.upper()}:\n")
            f.write("-" * 20 + "\n")
            for metric, value in metrics.items():
                if isinstance(value, (int, float)):
                    f.write(f"  {metric}: {value:.4f}\n")
            f.write("\n")
    
    logger.info(f"Demo results saved to: {output_dir}")


def main():
    """Main demonstration function."""
    parser = argparse.ArgumentParser(description='Zero-shot Image-Text Retrieval Demo')
    parser.add_argument('--config', type=str, help='Configuration file path')
    parser.add_argument('--demo_type', type=str, default='full', 
                       choices=['full', 'custom', 'visualization'],
                       help='Type of demonstration to run')
    parser.add_argument('--num_samples', type=int, default=500,
                       help='Number of samples for mock dataset')
    
    args = parser.parse_args()
    
    # Load configuration if provided
    config = {}
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"Loaded configuration from: {args.config}")
    
    print("="*60)
    print("ZERO-SHOT IMAGE-TEXT RETRIEVAL DEMONSTRATION")
    print("="*60)
    print(f"Demo Type: {args.demo_type}")
    print(f"Number of Samples: {args.num_samples}")
    print("="*60)
    
    try:
        if args.demo_type == 'full':
            # Run full demonstration
            results = demonstrate_retrieval_evaluation()
            save_demo_results(results)
            
        elif args.demo_type == 'custom':
            # Run custom demonstration
            demonstrate_custom_retrieval()
            
        elif args.demo_type == 'visualization':
            # Run visualization demonstration
            results = demonstrate_retrieval_evaluation()
            demonstrate_retrieval_visualization(results)
        
        print("\n" + "="*60)
        print("DEMONSTRATION COMPLETED SUCCESSFULLY!")
        print("="*60)
        print("This demo showed how to use the ZeroShotImageTextRetrievalEvaluator")
        print("for evaluating CLIP models on image-text retrieval tasks.")
        print("\nKey features demonstrated:")
        print("  - Image-to-text retrieval evaluation")
        print("  - Text-to-image retrieval evaluation")
        print("  - Bidirectional retrieval evaluation")
        print("  - Comprehensive metrics computation")
        print("  - Result visualization (when possible)")
        print("\nTo use with real data:")
        print("  1. Replace MockCLIPModel with actual CLIP model")
        print("  2. Replace mock dataset with real image-text dataset")
        print("  3. Use the provided configuration files")
        print("  4. Run the evaluation scripts")
        print("="*60)
        
    except Exception as e:
        logger.error(f"Demonstration failed: {e}")
        raise


if __name__ == '__main__':
    main()
