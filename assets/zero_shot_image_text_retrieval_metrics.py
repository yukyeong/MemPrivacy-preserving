"""
Zero-shot Image-Text Retrieval Evaluation Metrics

This module provides comprehensive metrics calculation for zero-shot image-text
retrieval evaluation, including Recall@K, Mean Rank, and other retrieval metrics.
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union, Any
import logging
import os
from datetime import datetime
from tqdm import tqdm

logger = logging.getLogger(__name__)


class ZeroShotImageTextRetrievalMetrics:
    """
    Zero-shot Image-Text Retrieval Evaluation Metrics Calculator.
    
    This class provides methods to compute various metrics for evaluating
    zero-shot image-text retrieval performance.
    """
    
    def __init__(self, device: str = 'cuda'):
        """
        Initialize the Zero-shot Image-Text Retrieval Metrics calculator.
        
        Args:
            device: Device to run computations on
        """
        self.device = device
        self.results_dir = "[path/to/MemPrivacy-preserving/]results/downstream_results"
        os.makedirs(self.results_dir, exist_ok=True)
    
    def compute_recall_at_k(
        self,
        similarities: torch.Tensor,
        k_values: List[int] = [1, 5, 10]
    ) -> Dict[str, float]:
        """
        Compute Recall@K metrics.
        
        Args:
            similarities: Similarity matrix [batch_size, batch_size]
            k_values: List of K values for Recall@K
            
        Returns:
            Dictionary containing Recall@K metrics
        """
        batch_size = similarities.size(0)
        metrics = {}
        
        # Get sorted indices (descending order)
        sorted_indices = torch.argsort(similarities, dim=1, descending=True)
        
        for k in k_values:
            # Check if the correct match is in top-k
            correct_matches = 0
            for i in range(batch_size):
                if i in sorted_indices[i, :k]:
                    correct_matches += 1
            
            recall_k = correct_matches / batch_size
            metrics[f'recall_at_{k}'] = recall_k
        
        return metrics
    
    def compute_mean_rank(
        self,
        similarities: torch.Tensor
    ) -> Dict[str, float]:
        """
        Compute mean rank metrics.
        
        Args:
            similarities: Similarity matrix [batch_size, batch_size]
            
        Returns:
            Dictionary containing mean rank metrics
        """
        batch_size = similarities.size(0)
        
        # Get sorted indices (descending order)
        sorted_indices = torch.argsort(similarities, dim=1, descending=True)
        
        ranks = []
        for i in range(batch_size):
            # Find rank of correct match
            rank = torch.where(sorted_indices[i] == i)[0].item() + 1
            ranks.append(rank)
        
        ranks = torch.tensor(ranks, dtype=torch.float32)
        
        metrics = {
            'mean_rank': ranks.mean().item(),
            'median_rank': ranks.median().item(),
            'std_rank': ranks.std().item(),
            'min_rank': ranks.min().item(),
            'max_rank': ranks.max().item()
        }
        
        return metrics
    
    def compute_median_rank(
        self,
        similarities: torch.Tensor
    ) -> Dict[str, float]:
        """
        Compute median rank metrics.
        
        Args:
            similarities: Similarity matrix [batch_size, batch_size]
            
        Returns:
            Dictionary containing median rank metrics
        """
        batch_size = similarities.size(0)
        
        # Get sorted indices (descending order)
        sorted_indices = torch.argsort(similarities, dim=1, descending=True)
        
        ranks = []
        for i in range(batch_size):
            # Find rank of correct match
            rank = torch.where(sorted_indices[i] == i)[0].item() + 1
            ranks.append(rank)
        
        ranks = torch.tensor(ranks, dtype=torch.float32)
        median_rank = ranks.median().item()
        
        metrics = {
            'median_rank': median_rank
        }
        
        return metrics
    
    def compute_image_to_text_metrics(
        self,
        similarities: torch.Tensor,
        k_values: List[int] = [1, 5, 10]
    ) -> Dict[str, float]:
        """
        Compute image-to-text retrieval metrics.
        
        Args:
            similarities: Similarity matrix [batch_size, batch_size]
            k_values: List of K values for Recall@K
            
        Returns:
            Dictionary containing image-to-text metrics
        """
        metrics = {}
        
        # Recall@K
        recall_metrics = self.compute_recall_at_k(similarities, k_values)
        for key, value in recall_metrics.items():
            metrics[f'image_to_text_{key}'] = value
        
        # Mean and median rank
        rank_metrics = self.compute_mean_rank(similarities)
        metrics['image_to_text_mean_rank'] = rank_metrics['mean_rank']
        metrics['image_to_text_median_rank'] = rank_metrics['median_rank']
        metrics['image_to_text_std_rank'] = rank_metrics['std_rank']
        metrics['image_to_text_min_rank'] = rank_metrics['min_rank']
        metrics['image_to_text_max_rank'] = rank_metrics['max_rank']
        
        return metrics
    
    def compute_text_to_image_metrics(
        self,
        similarities: torch.Tensor,
        k_values: List[int] = [1, 5, 10]
    ) -> Dict[str, float]:
        """
        Compute text-to-image retrieval metrics.
        
        Args:
            similarities: Similarity matrix [batch_size, batch_size]
            k_values: List of K values for Recall@K
            
        Returns:
            Dictionary containing text-to-image metrics
        """
        # Transpose similarity matrix for text-to-image retrieval
        similarities_t = similarities.T
        
        metrics = {}
        
        # Recall@K
        recall_metrics = self.compute_recall_at_k(similarities_t, k_values)
        for key, value in recall_metrics.items():
            metrics[f'text_to_image_{key}'] = value
        
        # Mean and median rank
        rank_metrics = self.compute_mean_rank(similarities_t)
        metrics['text_to_image_mean_rank'] = rank_metrics['mean_rank']
        metrics['text_to_image_median_rank'] = rank_metrics['median_rank']
        metrics['text_to_image_std_rank'] = rank_metrics['std_rank']
        metrics['text_to_image_min_rank'] = rank_metrics['min_rank']
        metrics['text_to_image_max_rank'] = rank_metrics['max_rank']
        
        return metrics
    
    def compute_mrr(
        self,
        similarities: torch.Tensor
    ) -> Dict[str, float]:
        """
        Compute Mean Reciprocal Rank (MRR).
        
        Args:
            similarities: Similarity matrix [batch_size, batch_size]
            
        Returns:
            Dictionary containing MRR metrics
        """
        batch_size = similarities.size(0)
        
        # Get sorted indices (descending order)
        sorted_indices = torch.argsort(similarities, dim=1, descending=True)
        
        reciprocal_ranks = []
        for i in range(batch_size):
            # Find rank of correct match
            rank = torch.where(sorted_indices[i] == i)[0].item() + 1
            reciprocal_ranks.append(1.0 / rank)
        
        reciprocal_ranks = torch.tensor(reciprocal_ranks, dtype=torch.float32)
        mrr = reciprocal_ranks.mean().item()
        
        metrics = {
            'mrr': mrr,
            'std_mrr': reciprocal_ranks.std().item()
        }
        
        return metrics
    
    def compute_map(
        self,
        similarities: torch.Tensor
    ) -> Dict[str, float]:
        """
        Compute Mean Average Precision (MAP).
        
        Args:
            similarities: Similarity matrix [batch_size, batch_size]
            
        Returns:
            Dictionary containing MAP metrics
        """
        batch_size = similarities.size(0)
        
        # Get sorted indices (descending order)
        sorted_indices = torch.argsort(similarities, dim=1, descending=True)
        
        average_precisions = []
        for i in range(batch_size):
            # Find rank of correct match
            rank = torch.where(sorted_indices[i] == i)[0].item() + 1
            # For single relevant item, AP = 1/rank
            ap = 1.0 / rank
            average_precisions.append(ap)
        
        average_precisions = torch.tensor(average_precisions, dtype=torch.float32)
        map_score = average_precisions.mean().item()
        
        metrics = {
            'map': map_score,
            'std_map': average_precisions.std().item()
        }
        
        return metrics
    
    def compute_similarity_statistics(
        self,
        similarities: torch.Tensor
    ) -> Dict[str, float]:
        """
        Compute similarity matrix statistics.
        
        Args:
            similarities: Similarity matrix [batch_size, batch_size]
            
        Returns:
            Dictionary containing similarity statistics
        """
        # Diagonal similarities (matching pairs)
        diagonal_similarities = torch.diagonal(similarities)
        
        # Off-diagonal similarities (non-matching pairs)
        mask = torch.eye(similarities.size(0), device=similarities.device).bool()
        off_diagonal_similarities = similarities[~mask]
        
        metrics = {
            'mean_diagonal_similarity': diagonal_similarities.mean().item(),
            'std_diagonal_similarity': diagonal_similarities.std().item(),
            'min_diagonal_similarity': diagonal_similarities.min().item(),
            'max_diagonal_similarity': diagonal_similarities.max().item(),
            'mean_off_diagonal_similarity': off_diagonal_similarities.mean().item(),
            'std_off_diagonal_similarity': off_diagonal_similarities.std().item(),
            'min_off_diagonal_similarity': off_diagonal_similarities.min().item(),
            'max_off_diagonal_similarity': off_diagonal_similarities.max().item(),
            'similarity_gap': (diagonal_similarities.mean() - off_diagonal_similarities.mean()).item()
        }
        
        return metrics
    
    def compute_comprehensive_retrieval_metrics(
        self,
        similarities: torch.Tensor,
        k_values: List[int] = [1, 5, 10]
    ) -> Dict[str, float]:
        """
        Compute comprehensive retrieval metrics.
        
        Args:
            similarities: Similarity matrix [batch_size, batch_size]
            k_values: List of K values for Recall@K
            
        Returns:
            Dictionary containing all retrieval metrics
        """
        metrics = {}
        
        # Image-to-text metrics
        i2t_metrics = self.compute_image_to_text_metrics(similarities, k_values)
        metrics.update(i2t_metrics)
        
        # Text-to-image metrics
        t2i_metrics = self.compute_text_to_image_metrics(similarities, k_values)
        metrics.update(t2i_metrics)
        
        # MRR and MAP
        mrr_metrics = self.compute_mrr(similarities)
        metrics.update(mrr_metrics)
        
        map_metrics = self.compute_map(similarities)
        metrics.update(map_metrics)
        
        # Similarity statistics
        similarity_stats = self.compute_similarity_statistics(similarities)
        metrics.update(similarity_stats)
        
        return metrics
    
    def evaluate_zero_shot_retrieval(
        self,
        model: torch.nn.Module,
        dataloader: torch.utils.data.DataLoader,
        experiment_name: str = "zero_shot_retrieval",
        k_values: List[int] = [1, 5, 10]
    ) -> Dict[str, float]:
        """
        Comprehensive evaluation of zero-shot image-text retrieval.
        
        Args:
            model: Model to evaluate
            dataloader: DataLoader for evaluation
            experiment_name: Name of the experiment
            k_values: List of K values for Recall@K
            
        Returns:
            Dictionary containing all evaluation metrics
        """
        model.eval()
        
        all_similarities = []
        num_samples = 0
        
        logger.info("Evaluating zero-shot image-text retrieval...")
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                    images, texts = batch[0], batch[1]
                else:
                    images = batch
                    texts = None
                
                images = images.to(self.device)
                if texts is not None:
                    texts = texts.to(self.device)
                
                # Get image and text features
                image_features = model.encode_image(images)
                text_features = model.encode_text(texts) if texts is not None else None
                
                # Normalize features
                image_features = F.normalize(image_features, dim=-1)
                if text_features is not None:
                    text_features = F.normalize(text_features, dim=-1)
                
                # Compute similarities
                if text_features is not None:
                    similarities = torch.matmul(image_features, text_features.T)
                else:
                    # If no text features, use image features for both
                    similarities = torch.matmul(image_features, image_features.T)
                
                all_similarities.append(similarities)
                num_samples += images.size(0)
        
        # Concatenate all similarities
        all_similarities = torch.cat(all_similarities, dim=0)
        
        # Compute comprehensive metrics
        metrics = self.compute_comprehensive_retrieval_metrics(all_similarities, k_values)
        
        # Add dataset information
        metrics['num_samples'] = num_samples
        metrics['experiment_name'] = experiment_name
        
        # Save metrics
        self.save_metrics_to_excel(metrics, experiment_name=experiment_name)
        
        return metrics
    
    def evaluate_batch_retrieval(
        self,
        model: torch.nn.Module,
        image_dataloader: torch.utils.data.DataLoader,
        text_dataloader: torch.utils.data.DataLoader,
        experiment_name: str = "batch_retrieval",
        k_values: List[int] = [1, 5, 10]
    ) -> Dict[str, float]:
        """
        Evaluate retrieval with separate image and text dataloaders.
        
        Args:
            model: Model to evaluate
            image_dataloader: DataLoader for images
            text_dataloader: DataLoader for texts
            experiment_name: Name of the experiment
            k_values: List of K values for Recall@K
            
        Returns:
            Dictionary containing all evaluation metrics
        """
        model.eval()
        
        # Extract all image features
        all_image_features = []
        logger.info("Extracting image features...")
        with torch.no_grad():
            for batch in tqdm(image_dataloader, desc="Processing images"):
                if isinstance(batch, (list, tuple)):
                    images = batch[0]
                else:
                    images = batch
                
                images = images.to(self.device)
                image_features = model.encode_image(images)
                image_features = F.normalize(image_features, dim=-1)
                all_image_features.append(image_features)
        
        all_image_features = torch.cat(all_image_features, dim=0)
        
        # Extract all text features
        all_text_features = []
        logger.info("Extracting text features...")
        with torch.no_grad():
            for batch in tqdm(text_dataloader, desc="Processing texts"):
                if isinstance(batch, (list, tuple)):
                    texts = batch[0]
                else:
                    texts = batch
                
                texts = texts.to(self.device)
                text_features = model.encode_text(texts)
                text_features = F.normalize(text_features, dim=-1)
                all_text_features.append(text_features)
        
        all_text_features = torch.cat(all_text_features, dim=0)
        
        # Compute similarity matrix
        logger.info("Computing similarity matrix...")
        similarities = torch.matmul(all_image_features, all_text_features.T)
        
        # Compute comprehensive metrics
        metrics = self.compute_comprehensive_retrieval_metrics(similarities, k_values)
        
        # Add dataset information
        metrics['num_images'] = all_image_features.size(0)
        metrics['num_texts'] = all_text_features.size(0)
        metrics['experiment_name'] = experiment_name
        
        # Save metrics
        self.save_metrics_to_excel(metrics, experiment_name=experiment_name)
        
        return metrics
    
    def save_metrics_to_excel(
        self,
        metrics: Dict[str, float],
        filename: Optional[str] = None,
        experiment_name: str = "zero_shot_retrieval"
    ) -> str:
        """
        Save metrics to Excel file.
        
        Args:
            metrics: Dictionary containing metrics
            filename: Optional custom filename
            experiment_name: Name of the experiment
            
        Returns:
            Path to saved Excel file
        """
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{experiment_name}_metrics_{timestamp}.xlsx"
        
        filepath = os.path.join(self.results_dir, filename)
        
        # Create DataFrame
        df = pd.DataFrame(list(metrics.items()), columns=['Metric', 'Value'])
        df['Experiment'] = experiment_name
        df['Timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Save to Excel
        df.to_excel(filepath, index=False, sheet_name='Zero_Shot_Retrieval_Metrics')
        
        logger.info(f"Zero-shot retrieval metrics saved to: {filepath}")
        return filepath
    
    def compare_models(
        self,
        models: Dict[str, torch.nn.Module],
        dataloader: torch.utils.data.DataLoader,
        experiment_name: str = "retrieval_model_comparison"
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare multiple models on zero-shot retrieval.
        
        Args:
            models: Dictionary of model names to models
            dataloader: DataLoader for evaluation
            experiment_name: Name of the experiment
            
        Returns:
            Dictionary containing metrics for each model
        """
        all_metrics = {}
        
        for model_name, model in models.items():
            logger.info(f"Evaluating model: {model_name}")
            metrics = self.evaluate_zero_shot_retrieval(
                model, dataloader, f"{experiment_name}_{model_name}"
            )
            all_metrics[model_name] = metrics
        
        # Create comparison DataFrame
        comparison_data = []
        for model_name, metrics in all_metrics.items():
            for metric_name, value in metrics.items():
                if isinstance(value, (int, float)):
                    comparison_data.append({
                        'Model': model_name,
                        'Metric': metric_name,
                        'Value': value
                    })
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Save comparison
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        comparison_filepath = os.path.join(
            self.results_dir, 
            f"{experiment_name}_comparison_{timestamp}.xlsx"
        )
        comparison_df.to_excel(comparison_filepath, index=False, sheet_name='Retrieval_Model_Comparison')
        
        logger.info(f"Retrieval model comparison saved to: {comparison_filepath}")
        
        return all_metrics


def main():
    """Example usage of ZeroShotImageTextRetrievalMetrics."""
    # Initialize metrics calculator
    retrieval_metrics = ZeroShotImageTextRetrievalMetrics()
    
    # Example usage with dummy data
    batch_size = 32
    
    # Create dummy similarity matrix
    similarities = torch.randn(batch_size, batch_size)
    
    # Compute metrics
    i2t_metrics = retrieval_metrics.compute_image_to_text_metrics(similarities)
    t2i_metrics = retrieval_metrics.compute_text_to_image_metrics(similarities)
    mrr_metrics = retrieval_metrics.compute_mrr(similarities)
    map_metrics = retrieval_metrics.compute_map(similarities)
    similarity_stats = retrieval_metrics.compute_similarity_statistics(similarities)
    
    print("Zero-shot Image-Text Retrieval Metrics:")
    for metrics_dict in [i2t_metrics, t2i_metrics, mrr_metrics, map_metrics, similarity_stats]:
        for key, value in metrics_dict.items():
            print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()







