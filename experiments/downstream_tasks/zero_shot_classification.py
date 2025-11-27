"""
Zero-shot Image Classification Downstream Task

This script evaluates CLIP models on zero-shot image classification tasks
including ImageNet and other classification datasets.
"""

import torch
import torch.nn.functional as F
import argparse
import yaml
import logging
from typing import Dict, List, Tuple, Any
import numpy as np
from pathlib import Path
import pandas as pd
from tqdm import tqdm

# Add src to path
import sys
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from utils.logger import setup_logger, log_experiment_start, log_experiment_end
from utils.metrics import MetricsCalculator


class ZeroShotClassificationEvaluator:
    """
    Zero-shot image classification evaluator for CLIP models.
    """
    
    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        """
        Initialize the evaluator.
        
        Args:
            config: Configuration dictionary
            logger: Logger instance
        """
        self.config = config
        self.logger = logger
        self.device = torch.device(config.get('device', 'cuda'))
        self.metrics_calculator = MetricsCalculator()
        
    def evaluate_model(
        self,
        model: torch.nn.Module,
        dataloader: torch.utils.data.DataLoader,
        class_names: List[str],
        dataset_name: str
    ) -> Dict[str, float]:
        """
        Evaluate model on zero-shot classification task.
        
        Args:
            model: CLIP model to evaluate
            dataloader: Data loader for the dataset
            class_names: List of class names
            dataset_name: Name of the dataset
            
        Returns:
            Dictionary containing evaluation metrics
        """
        self.logger.info(f"Evaluating {dataset_name} zero-shot classification...")
        
        model.eval()
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=f"Evaluating {dataset_name}"):
                images, labels = batch
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Prepare text prompts
                text_prompts = [f"a photo of a {class_name}" for class_name in class_names]
                
                # Get image features
                image_features = model.encode_image(images)
                image_features = F.normalize(image_features, dim=-1)
                
                # Get text features
                text_features = model.encode_text(text_prompts)
                text_features = F.normalize(text_features, dim=-1)
                
                # Compute similarities
                similarities = torch.matmul(image_features, text_features.T)
                
                # Get predictions
                probabilities = F.softmax(similarities, dim=-1)
                predictions = similarities.argmax(dim=-1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        # Compute metrics
        metrics = self.metrics_calculator.compute_classification_metrics(
            predictions=np.array(all_predictions),
            labels=np.array(all_labels),
            probabilities=np.array(all_probabilities)
        )
        
        self.logger.info(f"{dataset_name} Results:")
        for metric, value in metrics.items():
            self.logger.info(f"  {metric}: {value:.4f}")
        
        return metrics
    
    def evaluate_multiple_datasets(
        self,
        model: torch.nn.Module,
        datasets: Dict[str, Tuple[torch.utils.data.DataLoader, List[str]]]
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate model on multiple datasets.
        
        Args:
            model: CLIP model to evaluate
            datasets: Dictionary mapping dataset names to (dataloader, class_names)
            
        Returns:
            Dictionary containing results for each dataset
        """
        results = {}
        
        for dataset_name, (dataloader, class_names) in datasets.items():
            try:
                dataset_results = self.evaluate_model(
                    model, dataloader, class_names, dataset_name
                )
                results[dataset_name] = dataset_results
            except Exception as e:
                self.logger.error(f"Error evaluating {dataset_name}: {e}")
                results[dataset_name] = {}
        
        return results


def load_model(model_config: Dict[str, Any], device: torch.device) -> torch.nn.Module:
    """
    Load a CLIP model from configuration.
    
    Args:
        model_config: Model configuration
        device: Device to load model on
        
    Returns:
        Loaded model
    """
    # This is a placeholder implementation
    # In practice, you would load the actual CLIP model
    logger = logging.getLogger(__name__)
    logger.info(f"Loading model: {model_config['name']}")
    logger.info(f"Checkpoint: {model_config['checkpoint_path']}")
    
    # Placeholder model loading
    # You would implement actual model loading here
    model = None  # Load your model here
    
    return model


def load_datasets(dataset_config: Dict[str, Any]) -> Dict[str, Tuple[torch.utils.data.DataLoader, List[str]]]:
    """
    Load datasets for evaluation.
    
    Args:
        dataset_config: Dataset configuration
        
    Returns:
        Dictionary mapping dataset names to (dataloader, class_names)
    """
    datasets = {}
    
    # Load ImageNet
    if 'imagenet' in dataset_config:
        # Placeholder for ImageNet loading
        # You would implement actual dataset loading here
        pass
    
    # Load other datasets as needed
    # Add more dataset loading logic here
    
    return datasets


def main():
    """Main function for zero-shot classification evaluation."""
    parser = argparse.ArgumentParser(description='Zero-shot Image Classification Evaluation')
    parser.add_argument('--config', type=str, required=True, help='Configuration file path')
    parser.add_argument('--model_path', type=str, help='Path to model checkpoint')
    parser.add_argument('--output_dir', type=str, default='results/downstream_results', help='Output directory')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Override config with command line arguments
    if args.model_path:
        config['model']['checkpoint_path'] = args.model_path
    if args.device:
        config['device'] = args.device
    
    # Set up logging
    logger = setup_logger(
        name='ZeroShotClassification',
        level=logging.INFO,
        log_file=f"{args.output_dir}/zero_shot_classification.log"
    )
    
    # Log experiment start
    log_experiment_start('Zero-shot Classification', config, logger)
    
    try:
        # Load model
        device = torch.device(config['device'])
        model = load_model(config['model'], device)
        
        # Load datasets
        datasets = load_datasets(config['datasets'])
        
        # Initialize evaluator
        evaluator = ZeroShotClassificationEvaluator(config, logger)
        
        # Evaluate on all datasets
        results = evaluator.evaluate_multiple_datasets(model, datasets)
        
        # Save results
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save results to Excel
        results_df = pd.DataFrame(results).T
        results_file = output_dir / 'zero_shot_classification_results.xlsx'
        results_df.to_excel(results_file)
        
        logger.info(f"Results saved to: {results_file}")
        
        # Log experiment end
        log_experiment_end('Zero-shot Classification', results, logger)
        
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        raise


if __name__ == '__main__':
    main()















