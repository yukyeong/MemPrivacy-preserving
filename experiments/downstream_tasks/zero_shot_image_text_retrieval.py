"""
Zero-shot Image-Text Retrieval Downstream Task

This script evaluates CLIP models on zero-shot image-text retrieval tasks
including image-to-text retrieval and text-to-image retrieval functionality.
It supports various retrieval datasets and provides comprehensive evaluation metrics.
"""

import torch
import torch.nn.functional as F
import argparse
import yaml
import logging
from typing import Dict, List, Tuple, Any, Optional
import numpy as np
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import json
import os
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
import sys
sys.path.append(str(Path(__file__).parent.parent.parent / "src"))

from utils.logger import setup_logger, log_experiment_start, log_experiment_end
from utils.metrics import MetricsCalculator


class ZeroShotImageTextRetrievalEvaluator:
    """
    Zero-shot image-text retrieval evaluator for CLIP models.
    
    This class provides comprehensive evaluation for both image-to-text and
    text-to-image retrieval tasks using CLIP models.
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
        self.k_values = config.get('k_values', [1, 5, 10, 20, 50])
        
    def evaluate_image_to_text_retrieval(
        self,
        model: torch.nn.Module,
        dataloader: torch.utils.data.DataLoader,
        dataset_name: str
    ) -> Dict[str, float]:
        """
        Evaluate image-to-text retrieval performance.
        
        Args:
            model: CLIP model to evaluate
            dataloader: Data loader containing (images, texts, labels)
            dataset_name: Name of the dataset
            
        Returns:
            Dictionary containing retrieval metrics
        """
        self.logger.info(f"Evaluating {dataset_name} image-to-text retrieval...")
        
        model.eval()
        all_image_features = []
        all_text_features = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=f"Extracting features for {dataset_name}"):
                images, texts, labels = batch
                images = images.to(self.device)
                texts = texts.to(self.device)
                labels = labels.to(self.device)
                
                # Get image features
                image_features = model.encode_image(images)
                image_features = F.normalize(image_features, dim=-1)
                
                # Get text features
                text_features = model.encode_text(texts)
                text_features = F.normalize(text_features, dim=-1)
                
                all_image_features.append(image_features.cpu())
                all_text_features.append(text_features.cpu())
                all_labels.append(labels.cpu())
        
        # Concatenate all features
        image_features = torch.cat(all_image_features, dim=0)
        text_features = torch.cat(all_text_features, dim=0)
        labels = torch.cat(all_labels, dim=0)
        
        # Compute similarity matrix
        similarities = torch.matmul(image_features, text_features.T)
        
        # Compute retrieval metrics
        metrics = self._compute_retrieval_metrics(
            similarities, labels, self.k_values, "i2t"
        )
        
        self.logger.info(f"{dataset_name} Image-to-Text Results:")
        for metric, value in metrics.items():
            self.logger.info(f"  {metric}: {value:.4f}")
        
        return metrics
    
    def evaluate_text_to_image_retrieval(
        self,
        model: torch.nn.Module,
        dataloader: torch.utils.data.DataLoader,
        dataset_name: str
    ) -> Dict[str, float]:
        """
        Evaluate text-to-image retrieval performance.
        
        Args:
            model: CLIP model to evaluate
            dataloader: Data loader containing (images, texts, labels)
            dataset_name: Name of the dataset
            
        Returns:
            Dictionary containing retrieval metrics
        """
        self.logger.info(f"Evaluating {dataset_name} text-to-image retrieval...")
        
        model.eval()
        all_image_features = []
        all_text_features = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=f"Extracting features for {dataset_name}"):
                images, texts, labels = batch
                images = images.to(self.device)
                texts = texts.to(self.device)
                labels = labels.to(self.device)
                
                # Get image features
                image_features = model.encode_image(images)
                image_features = F.normalize(image_features, dim=-1)
                
                # Get text features
                text_features = model.encode_text(texts)
                text_features = F.normalize(text_features, dim=-1)
                
                all_image_features.append(image_features.cpu())
                all_text_features.append(text_features.cpu())
                all_labels.append(labels.cpu())
        
        # Concatenate all features
        image_features = torch.cat(all_image_features, dim=0)
        text_features = torch.cat(all_text_features, dim=0)
        labels = torch.cat(all_labels, dim=0)
        
        # Compute similarity matrix (transpose for text-to-image)
        similarities = torch.matmul(text_features, image_features.T)
        
        # Compute retrieval metrics
        metrics = self._compute_retrieval_metrics(
            similarities, labels, self.k_values, "t2i"
        )
        
        self.logger.info(f"{dataset_name} Text-to-Image Results:")
        for metric, value in metrics.items():
            self.logger.info(f"  {metric}: {value:.4f}")
        
        return metrics
    
    def evaluate_bidirectional_retrieval(
        self,
        model: torch.nn.Module,
        dataloader: torch.utils.data.DataLoader,
        dataset_name: str
    ) -> Dict[str, Dict[str, float]]:
        """
        Evaluate both image-to-text and text-to-image retrieval.
        
        Args:
            model: CLIP model to evaluate
            dataloader: Data loader containing (images, texts, labels)
            dataset_name: Name of the dataset
            
        Returns:
            Dictionary containing both retrieval results
        """
        self.logger.info(f"Evaluating {dataset_name} bidirectional retrieval...")
        
        # Get both retrieval results
        i2t_results = self.evaluate_image_to_text_retrieval(model, dataloader, dataset_name)
        t2i_results = self.evaluate_text_to_image_retrieval(model, dataloader, dataset_name)
        
        # Compute average metrics
        avg_results = {}
        for k in self.k_values:
            avg_results[f'recall@{k}'] = (i2t_results[f'recall_i2t@{k}'] + t2i_results[f'recall_t2i@{k}']) / 2
        
        avg_results['mrr'] = (i2t_results['mrr_i2t'] + t2i_results['mrr_t2i']) / 2
        avg_results['ndcg'] = (i2t_results['ndcg_i2t'] + t2i_results['ndcg_t2i']) / 2
        
        return {
            'image_to_text': i2t_results,
            'text_to_image': t2i_results,
            'average': avg_results
        }
    
    def _compute_retrieval_metrics(
        self,
        similarities: torch.Tensor,
        labels: torch.Tensor,
        k_values: List[int],
        retrieval_type: str
    ) -> Dict[str, float]:
        """
        Compute retrieval metrics from similarity matrix.
        
        Args:
            similarities: Similarity matrix [batch_size, batch_size]
            labels: Ground truth labels [batch_size]
            k_values: List of k values for Recall@K
            retrieval_type: Type of retrieval ("i2t" or "t2i")
            
        Returns:
            Dictionary containing retrieval metrics
        """
        batch_size = similarities.size(0)
        metrics = {}
        
        # Compute Recall@K for each k value
        for k in k_values:
            _, top_k_indices = torch.topk(similarities, k, dim=1)
            correct = 0
            
            for i in range(batch_size):
                if labels[i] in top_k_indices[i]:
                    correct += 1
            
            recall_at_k = correct / batch_size
            metrics[f'recall_{retrieval_type}@{k}'] = recall_at_k
        
        # Compute Mean Reciprocal Rank (MRR)
        mrr_scores = []
        for i in range(batch_size):
            # Find rank of correct item
            sorted_indices = torch.argsort(similarities[i], descending=True)
            rank = (sorted_indices == labels[i]).nonzero(as_tuple=True)[0].item() + 1
            mrr_scores.append(1.0 / rank)
        
        metrics[f'mrr_{retrieval_type}'] = np.mean(mrr_scores)
        
        # Compute Normalized Discounted Cumulative Gain (NDCG)
        ndcg_scores = []
        for i in range(batch_size):
            sorted_indices = torch.argsort(similarities[i], descending=True)
            rank = (sorted_indices == labels[i]).nonzero(as_tuple=True)[0].item() + 1
            ndcg_scores.append(1.0 / np.log2(rank + 1))
        
        metrics[f'ndcg_{retrieval_type}'] = np.mean(ndcg_scores)
        
        return metrics
    
    def visualize_retrieval_results(
        self,
        results: Dict[str, Dict[str, float]],
        output_dir: Path,
        dataset_name: str
    ) -> None:
        """
        Visualize retrieval results with plots.
        
        Args:
            results: Retrieval results dictionary
            output_dir: Output directory for plots
            dataset_name: Name of the dataset
        """
        # Create plots directory
        plots_dir = output_dir / "plots"
        plots_dir.mkdir(exist_ok=True)
        
        # Plot Recall@K curves
        self._plot_recall_curves(results, plots_dir, dataset_name)
        
        # Plot comparison between i2t and t2i
        self._plot_retrieval_comparison(results, plots_dir, dataset_name)
        
        # Plot metric heatmap
        self._plot_metrics_heatmap(results, plots_dir, dataset_name)
    
    def _plot_recall_curves(
        self,
        results: Dict[str, Dict[str, float]],
        plots_dir: Path,
        dataset_name: str
    ) -> None:
        """Plot Recall@K curves for both retrieval directions."""
        plt.figure(figsize=(10, 6))
        
        k_values = self.k_values
        i2t_recalls = [results['image_to_text'][f'recall_i2t@{k}'] for k in k_values]
        t2i_recalls = [results['text_to_image'][f'recall_t2i@{k}'] for k in k_values]
        
        plt.plot(k_values, i2t_recalls, 'o-', label='Image-to-Text', linewidth=2, markersize=6)
        plt.plot(k_values, t2i_recalls, 's-', label='Text-to-Image', linewidth=2, markersize=6)
        
        plt.xlabel('K (Number of Retrieved Items)')
        plt.ylabel('Recall@K')
        plt.title(f'Recall@K Curves - {dataset_name}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xscale('log')
        
        plt.tight_layout()
        plt.savefig(plots_dir / f'{dataset_name}_recall_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_retrieval_comparison(
        self,
        results: Dict[str, Dict[str, float]],
        plots_dir: Path,
        dataset_name: str
    ) -> None:
        """Plot comparison between image-to-text and text-to-image retrieval."""
        metrics = ['mrr', 'ndcg']
        i2t_values = [results['image_to_text'][f'{metric}_i2t'] for metric in metrics]
        t2i_values = [results['text_to_image'][f'{metric}_t2i'] for metric in metrics]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(8, 6))
        bars1 = ax.bar(x - width/2, i2t_values, width, label='Image-to-Text', alpha=0.8)
        bars2 = ax.bar(x + width/2, t2i_values, width, label='Text-to-Image', alpha=0.8)
        
        ax.set_xlabel('Metrics')
        ax.set_ylabel('Score')
        ax.set_title(f'Retrieval Performance Comparison - {dataset_name}')
        ax.set_xticks(x)
        ax.set_xticklabels([metric.upper() for metric in metrics])
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.3f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(plots_dir / f'{dataset_name}_retrieval_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_metrics_heatmap(
        self,
        results: Dict[str, Dict[str, float]],
        plots_dir: Path,
        dataset_name: str
    ) -> None:
        """Plot heatmap of all metrics."""
        # Prepare data for heatmap
        metrics_data = []
        metric_names = []
        
        for k in self.k_values:
            metrics_data.append([
                results['image_to_text'][f'recall_i2t@{k}'],
                results['text_to_image'][f'recall_t2i@{k}']
            ])
            metric_names.append(f'Recall@{k}')
        
        # Add MRR and NDCG
        metrics_data.append([
            results['image_to_text']['mrr_i2t'],
            results['text_to_image']['mrr_t2i']
        ])
        metric_names.append('MRR')
        
        metrics_data.append([
            results['image_to_text']['ndcg_i2t'],
            results['text_to_image']['ndcg_t2i']
        ])
        metric_names.append('NDCG')
        
        # Create heatmap
        plt.figure(figsize=(8, 10))
        sns.heatmap(metrics_data, 
                   xticklabels=['Image-to-Text', 'Text-to-Image'],
                   yticklabels=metric_names,
                   annot=True, 
                   fmt='.3f',
                   cmap='YlOrRd',
                   cbar_kws={'label': 'Score'})
        
        plt.title(f'Retrieval Metrics Heatmap - {dataset_name}')
        plt.tight_layout()
        plt.savefig(plots_dir / f'{dataset_name}_metrics_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()


class ImageTextRetrievalDataset(torch.utils.data.Dataset):
    """
    Custom dataset for image-text retrieval evaluation.
    
    This dataset handles image-text pairs with proper preprocessing
    for CLIP model evaluation.
    """
    
    def __init__(
        self,
        image_paths: List[str],
        texts: List[str],
        labels: List[int],
        preprocess_fn,
        tokenizer_fn
    ):
        """
        Initialize the dataset.
        
        Args:
            image_paths: List of image file paths
            texts: List of text descriptions
            labels: List of labels (for evaluation)
            preprocess_fn: Image preprocessing function
            tokenizer_fn: Text tokenization function
        """
        self.image_paths = image_paths
        self.texts = texts
        self.labels = labels
        self.preprocess_fn = preprocess_fn
        self.tokenizer_fn = tokenizer_fn
        
        assert len(image_paths) == len(texts) == len(labels), \
            "Image paths, texts, and labels must have the same length"
    
    def __len__(self) -> int:
        """Return dataset length."""
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Get item from dataset.
        
        Args:
            idx: Index of the item
            
        Returns:
            Tuple of (image_tensor, text_tensor, label)
        """
        # Load and preprocess image
        image_path = self.image_paths[idx]
        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.preprocess_fn(image)
        except Exception as e:
            # Handle corrupted images
            logging.warning(f"Error loading image {image_path}: {e}")
            # Return a blank image
            image_tensor = torch.zeros(3, 224, 224)
        
        # Tokenize text
        text = self.texts[idx]
        text_tensor = self.tokenizer_fn(text)
        
        # Get label
        label = self.labels[idx]
        
        return image_tensor, text_tensor, label


def load_model(model_config: Dict[str, Any], device: torch.device) -> Tuple[torch.nn.Module, Any, Any]:
    """
    Load a CLIP model from configuration.
    
    Args:
        model_config: Model configuration
        device: Device to load model on
        
    Returns:
        Tuple of (model, preprocess_fn, tokenizer_fn)
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Loading model: {model_config['name']}")
    
    # This is a placeholder implementation
    # In practice, you would load the actual CLIP model
    # For example, using open_clip or clip libraries
    
    # Placeholder model loading
    model = None  # Load your model here
    preprocess_fn = None  # Load preprocessing function
    tokenizer_fn = None  # Load tokenizer function
    
    logger.info(f"Model loaded successfully")
    
    return model, preprocess_fn, tokenizer_fn


def load_retrieval_datasets(
    dataset_config: Dict[str, Any],
    preprocess_fn: Any,
    tokenizer_fn: Any
) -> Dict[str, torch.utils.data.DataLoader]:
    """
    Load datasets for image-text retrieval evaluation.
    
    Args:
        dataset_config: Dataset configuration
        preprocess_fn: Image preprocessing function
        tokenizer_fn: Text tokenization function
        
    Returns:
        Dictionary mapping dataset names to dataloaders
    """
    datasets = {}
    
    # Load COCO dataset
    if 'coco' in dataset_config:
        coco_config = dataset_config['coco']
        # Placeholder for COCO dataset loading
        # You would implement actual dataset loading here
        pass
    
    # Load Flickr30K dataset
    if 'flickr30k' in dataset_config:
        flickr_config = dataset_config['flickr30k']
        # Placeholder for Flickr30K dataset loading
        # You would implement actual dataset loading here
        pass
    
    # Load custom dataset
    if 'custom' in dataset_config:
        custom_config = dataset_config['custom']
        # Placeholder for custom dataset loading
        # You would implement actual dataset loading here
        pass
    
    return datasets


def create_sample_dataset(
    num_samples: int = 1000,
    preprocess_fn: Any = None,
    tokenizer_fn: Any = None
) -> torch.utils.data.DataLoader:
    """
    Create a sample dataset for testing purposes.
    
    Args:
        num_samples: Number of samples to create
        preprocess_fn: Image preprocessing function
        tokenizer_fn: Text tokenization function
        
    Returns:
        DataLoader with sample data
    """
    # Create sample data
    image_paths = [f"sample_image_{i}.jpg" for i in range(num_samples)]
    texts = [f"Sample text description {i}" for i in range(num_samples)]
    labels = list(range(num_samples))
    
    # Create dataset
    dataset = ImageTextRetrievalDataset(
        image_paths=image_paths,
        texts=texts,
        labels=labels,
        preprocess_fn=preprocess_fn,
        tokenizer_fn=tokenizer_fn
    )
    
    # Create dataloader
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    return dataloader


def main():
    """Main function for zero-shot image-text retrieval evaluation."""
    parser = argparse.ArgumentParser(description='Zero-shot Image-Text Retrieval Evaluation')
    parser.add_argument('--config', type=str, required=True, help='Configuration file path')
    parser.add_argument('--model_path', type=str, help='Path to model checkpoint')
    parser.add_argument('--output_dir', type=str, default='results/retrieval_results', help='Output directory')
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    parser.add_argument('--visualize', action='store_true', help='Generate visualization plots')
    parser.add_argument('--sample_data', action='store_true', help='Use sample data for testing')
    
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
        name='ZeroShotImageTextRetrieval',
        level=logging.INFO,
        log_file=f"{args.output_dir}/zero_shot_retrieval.log"
    )
    
    # Log experiment start
    log_experiment_start('Zero-shot Image-Text Retrieval', config, logger)
    
    try:
        # Load model
        device = torch.device(config['device'])
        model, preprocess_fn, tokenizer_fn = load_model(config['model'], device)
        
        # Load datasets
        if args.sample_data:
            logger.info("Using sample data for testing")
            datasets = {
                'sample': create_sample_dataset(
                    num_samples=config.get('sample_size', 1000),
                    preprocess_fn=preprocess_fn,
                    tokenizer_fn=tokenizer_fn
                )
            }
        else:
            datasets = load_retrieval_datasets(config['datasets'], preprocess_fn, tokenizer_fn)
        
        # Initialize evaluator
        evaluator = ZeroShotImageTextRetrievalEvaluator(config, logger)
        
        # Evaluate on all datasets
        all_results = {}
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        for dataset_name, dataloader in datasets.items():
            logger.info(f"Evaluating dataset: {dataset_name}")
            
            # Evaluate bidirectional retrieval
            results = evaluator.evaluate_bidirectional_retrieval(
                model, dataloader, dataset_name
            )
            all_results[dataset_name] = results
            
            # Generate visualizations if requested
            if args.visualize:
                evaluator.visualize_retrieval_results(
                    results, output_dir, dataset_name
                )
        
        # Save results
        # Save detailed results as JSON
        results_file = output_dir / 'retrieval_results.json'
        with open(results_file, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        
        # Save summary results as Excel
        summary_data = []
        for dataset_name, results in all_results.items():
            for direction, metrics in results.items():
                if direction != 'average':
                    for metric, value in metrics.items():
                        summary_data.append({
                            'Dataset': dataset_name,
                            'Direction': direction,
                            'Metric': metric,
                            'Value': value
                        })
        
        summary_df = pd.DataFrame(summary_data)
        excel_file = output_dir / 'retrieval_results_summary.xlsx'
        summary_df.to_excel(excel_file, index=False)
        
        logger.info(f"Results saved to: {results_file}")
        logger.info(f"Summary saved to: {excel_file}")
        
        # Log experiment end
        log_experiment_end('Zero-shot Image-Text Retrieval', all_results, logger)
        
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        raise


if __name__ == '__main__':
    main()
