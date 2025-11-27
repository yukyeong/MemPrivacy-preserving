"""
Zero-shot Classification Evaluation Metrics

This module provides comprehensive metrics calculation for zero-shot classification
evaluation, including Top-1 and Top-5 accuracy metrics for CLIP-KD models.
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union, Any
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)
import logging
import os
from datetime import datetime
from tqdm import tqdm

logger = logging.getLogger(__name__)


class ZeroShotClassificationMetrics:
    """
    Zero-shot Classification Evaluation Metrics Calculator.
    
    This class provides methods to compute various metrics for evaluating
    zero-shot classification performance on different datasets.
    """
    
    def __init__(self, device: str = 'cuda'):
        """
        Initialize the Zero-shot Classification Metrics calculator.
        
        Args:
            device: Device to run computations on
        """
        self.device = device
        self.results_dir = "[path/to/MemPrivacy-preserving/]results/downstream_results"
        os.makedirs(self.results_dir, exist_ok=True)
    
    def compute_top_k_accuracy(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        k_values: List[int] = [1, 5]
    ) -> Dict[str, float]:
        """
        Compute Top-K accuracy metrics.
        
        Args:
            predictions: Model predictions [batch_size, num_classes]
            targets: True labels [batch_size]
            k_values: List of K values for Top-K accuracy
            
        Returns:
            Dictionary containing Top-K accuracy metrics
        """
        metrics = {}
        
        # Get top-k predictions
        top_k_predictions = torch.topk(predictions, max(k_values), dim=1)[1]
        
        for k in k_values:
            # Check if target is in top-k predictions
            correct = torch.any(top_k_predictions[:, :k] == targets.unsqueeze(1), dim=1)
            top_k_acc = correct.float().mean().item()
            metrics[f'top_{k}_accuracy'] = top_k_acc
        
        return metrics
    
    def compute_classification_metrics(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        class_names: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """
        Compute comprehensive classification metrics.
        
        Args:
            predictions: Model predictions [batch_size, num_classes]
            targets: True labels [batch_size]
            class_names: Optional list of class names
            
        Returns:
            Dictionary containing classification metrics
        """
        # Get predicted classes
        predicted_classes = torch.argmax(predictions, dim=1)
        
        # Convert to numpy for sklearn metrics
        pred_np = predicted_classes.cpu().numpy()
        target_np = targets.cpu().numpy()
        
        metrics = {}
        
        # Basic accuracy
        metrics['accuracy'] = accuracy_score(target_np, pred_np)
        
        # Precision, Recall, F1-Score
        metrics['precision_macro'] = precision_score(target_np, pred_np, average='macro', zero_division=0)
        metrics['precision_weighted'] = precision_score(target_np, pred_np, average='weighted', zero_division=0)
        metrics['recall_macro'] = recall_score(target_np, pred_np, average='macro', zero_division=0)
        metrics['recall_weighted'] = recall_score(target_np, pred_np, average='weighted', zero_division=0)
        metrics['f1_macro'] = f1_score(target_np, pred_np, average='macro', zero_division=0)
        metrics['f1_weighted'] = f1_score(target_np, pred_np, average='weighted', zero_division=0)
        
        # Per-class metrics
        precision_per_class = precision_score(target_np, pred_np, average=None, zero_division=0)
        recall_per_class = recall_score(target_np, pred_np, average=None, zero_division=0)
        f1_per_class = f1_score(target_np, pred_np, average=None, zero_division=0)
        
        if class_names is not None:
            for i, class_name in enumerate(class_names):
                if i < len(precision_per_class):
                    metrics[f'precision_{class_name}'] = precision_per_class[i]
                    metrics[f'recall_{class_name}'] = recall_per_class[i]
                    metrics[f'f1_{class_name}'] = f1_per_class[i]
        
        # Confidence metrics
        max_probs = torch.max(F.softmax(predictions, dim=1), dim=1)[0]
        metrics['mean_confidence'] = max_probs.mean().item()
        metrics['std_confidence'] = max_probs.std().item()
        metrics['min_confidence'] = max_probs.min().item()
        metrics['max_confidence'] = max_probs.max().item()
        
        return metrics
    
    def compute_per_class_accuracy(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        class_names: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """
        Compute per-class accuracy metrics.
        
        Args:
            predictions: Model predictions [batch_size, num_classes]
            targets: True labels [batch_size]
            class_names: Optional list of class names
            
        Returns:
            Dictionary containing per-class accuracy metrics
        """
        predicted_classes = torch.argmax(predictions, dim=1)
        pred_np = predicted_classes.cpu().numpy()
        target_np = targets.cpu().numpy()
        
        metrics = {}
        unique_classes = np.unique(target_np)
        
        for class_id in unique_classes:
            class_mask = target_np == class_id
            if np.sum(class_mask) > 0:
                class_accuracy = accuracy_score(
                    target_np[class_mask], 
                    pred_np[class_mask]
                )
                
                if class_names is not None and class_id < len(class_names):
                    class_name = class_names[class_id]
                    metrics[f'accuracy_{class_name}'] = class_accuracy
                else:
                    metrics[f'accuracy_class_{class_id}'] = class_accuracy
        
        return metrics
    
    def compute_confidence_metrics(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor
    ) -> Dict[str, float]:
        """
        Compute confidence-related metrics.
        
        Args:
            predictions: Model predictions [batch_size, num_classes]
            targets: True labels [batch_size]
            
        Returns:
            Dictionary containing confidence metrics
        """
        # Get probabilities
        probabilities = F.softmax(predictions, dim=1)
        
        # Get predicted classes and their confidence
        predicted_classes = torch.argmax(predictions, dim=1)
        max_probs = torch.max(probabilities, dim=1)[0]
        
        # Separate correct and incorrect predictions
        correct_mask = predicted_classes == targets
        correct_confidences = max_probs[correct_mask]
        incorrect_confidences = max_probs[~correct_mask]
        
        metrics = {}
        
        # Overall confidence statistics
        metrics['mean_confidence'] = max_probs.mean().item()
        metrics['std_confidence'] = max_probs.std().item()
        metrics['min_confidence'] = max_probs.min().item()
        metrics['max_confidence'] = max_probs.max().item()
        
        # Confidence for correct predictions
        if len(correct_confidences) > 0:
            metrics['mean_confidence_correct'] = correct_confidences.mean().item()
            metrics['std_confidence_correct'] = correct_confidences.std().item()
        else:
            metrics['mean_confidence_correct'] = 0.0
            metrics['std_confidence_correct'] = 0.0
        
        # Confidence for incorrect predictions
        if len(incorrect_confidences) > 0:
            metrics['mean_confidence_incorrect'] = incorrect_confidences.mean().item()
            metrics['std_confidence_incorrect'] = incorrect_confidences.std().item()
        else:
            metrics['mean_confidence_incorrect'] = 0.0
            metrics['std_confidence_incorrect'] = 0.0
        
        # Confidence gap
        if len(correct_confidences) > 0 and len(incorrect_confidences) > 0:
            metrics['confidence_gap'] = (correct_confidences.mean() - incorrect_confidences.mean()).item()
        else:
            metrics['confidence_gap'] = 0.0
        
        return metrics
    
    def compute_entropy_metrics(
        self,
        predictions: torch.Tensor
    ) -> Dict[str, float]:
        """
        Compute entropy-based metrics for prediction uncertainty.
        
        Args:
            predictions: Model predictions [batch_size, num_classes]
            
        Returns:
            Dictionary containing entropy metrics
        """
        # Get probabilities
        probabilities = F.softmax(predictions, dim=1)
        
        # Compute entropy
        entropy = -torch.sum(probabilities * torch.log(probabilities + 1e-8), dim=1)
        
        metrics = {
            'mean_entropy': entropy.mean().item(),
            'std_entropy': entropy.std().item(),
            'min_entropy': entropy.min().item(),
            'max_entropy': entropy.max().item()
        }
        
        return metrics
    
    def evaluate_zero_shot_classification(
        self,
        model: torch.nn.Module,
        dataloader: torch.utils.data.DataLoader,
        class_names: List[str],
        templates: List[str],
        experiment_name: str = "zero_shot_classification",
        k_values: List[int] = [1, 5]
    ) -> Dict[str, float]:
        """
        Comprehensive evaluation of zero-shot classification.
        
        Args:
            model: Model to evaluate
            dataloader: DataLoader for evaluation
            class_names: List of class names
            templates: List of text templates for zero-shot classification
            experiment_name: Name of the experiment
            k_values: List of K values for Top-K accuracy
            
        Returns:
            Dictionary containing all evaluation metrics
        """
        model.eval()
        
        # Build zero-shot classifier
        logger.info("Building zero-shot classifier...")
        classifier = self._build_zero_shot_classifier(model, class_names, templates)
        
        all_predictions = []
        all_targets = []
        all_confidences = []
        
        logger.info("Evaluating zero-shot classification...")
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Evaluating"):
                images, targets = batch[0], batch[1]
                images = images.to(self.device)
                targets = targets.to(self.device)
                
                # Get image features
                image_features = model.encode_image(images)
                image_features = F.normalize(image_features, dim=-1)
                
                # Compute logits
                logits = 100.0 * torch.matmul(image_features, classifier)
                
                # Get predictions and confidences
                predictions = F.softmax(logits, dim=1)
                confidences = torch.max(predictions, dim=1)[0]
                
                all_predictions.append(logits)
                all_targets.append(targets)
                all_confidences.append(confidences)
        
        # Concatenate all results
        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        all_confidences = torch.cat(all_confidences, dim=0)
        
        # Compute all metrics
        metrics = {}
        
        # Top-K accuracy
        top_k_metrics = self.compute_top_k_accuracy(all_predictions, all_targets, k_values)
        metrics.update(top_k_metrics)
        
        # Classification metrics
        classification_metrics = self.compute_classification_metrics(
            all_predictions, all_targets, class_names
        )
        metrics.update(classification_metrics)
        
        # Per-class accuracy
        per_class_metrics = self.compute_per_class_accuracy(
            all_predictions, all_targets, class_names
        )
        metrics.update(per_class_metrics)
        
        # Confidence metrics
        confidence_metrics = self.compute_confidence_metrics(all_predictions, all_targets)
        metrics.update(confidence_metrics)
        
        # Entropy metrics
        entropy_metrics = self.compute_entropy_metrics(all_predictions)
        metrics.update(entropy_metrics)
        
        # Dataset information
        metrics['num_samples'] = len(all_targets)
        metrics['num_classes'] = len(class_names)
        metrics['experiment_name'] = experiment_name
        
        # Save metrics
        self.save_metrics_to_excel(metrics, experiment_name=experiment_name)
        
        return metrics
    
    def _build_zero_shot_classifier(
        self,
        model: torch.nn.Module,
        class_names: List[str],
        templates: List[str]
    ) -> torch.Tensor:
        """
        Build zero-shot classifier from class names and templates.
        
        Args:
            model: Model to use for text encoding
            class_names: List of class names
            templates: List of text templates
            
        Returns:
            Zero-shot classifier weights
        """
        from open_clip import get_tokenizer
        
        tokenizer = get_tokenizer(model.model_name if hasattr(model, 'model_name') else 'ViT-B-32')
        
        with torch.no_grad():
            zeroshot_weights = []
            for classname in tqdm(class_names, desc="Building classifier"):
                texts = [template.format(classname) for template in templates]
                texts = tokenizer(texts).to(self.device)
                
                # Get text embeddings
                text_embeddings = model.encode_text(texts)
                text_embeddings = F.normalize(text_embeddings, dim=-1)
                
                # Average over templates
                class_embedding = text_embeddings.mean(dim=0)
                class_embedding = class_embedding / class_embedding.norm()
                zeroshot_weights.append(class_embedding)
            
            zeroshot_weights = torch.stack(zeroshot_weights, dim=1).to(self.device)
        
        return zeroshot_weights
    
    def save_metrics_to_excel(
        self,
        metrics: Dict[str, float],
        filename: Optional[str] = None,
        experiment_name: str = "zero_shot_classification"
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
        df.to_excel(filepath, index=False, sheet_name='Zero_Shot_Classification_Metrics')
        
        logger.info(f"Zero-shot classification metrics saved to: {filepath}")
        return filepath
    
    def compare_models(
        self,
        models: Dict[str, torch.nn.Module],
        dataloader: torch.utils.data.DataLoader,
        class_names: List[str],
        templates: List[str],
        experiment_name: str = "model_comparison"
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare multiple models on zero-shot classification.
        
        Args:
            models: Dictionary of model names to models
            dataloader: DataLoader for evaluation
            class_names: List of class names
            templates: List of text templates
            experiment_name: Name of the experiment
            
        Returns:
            Dictionary containing metrics for each model
        """
        all_metrics = {}
        
        for model_name, model in models.items():
            logger.info(f"Evaluating model: {model_name}")
            metrics = self.evaluate_zero_shot_classification(
                model, dataloader, class_names, templates,
                f"{experiment_name}_{model_name}"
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
        comparison_df.to_excel(comparison_filepath, index=False, sheet_name='Model_Comparison')
        
        logger.info(f"Model comparison saved to: {comparison_filepath}")
        
        return all_metrics


def main():
    """Example usage of ZeroShotClassificationMetrics."""
    # Initialize metrics calculator
    classification_metrics = ZeroShotClassificationMetrics()
    
    # Example usage with dummy data
    batch_size = 32
    num_classes = 1000
    
    # Create dummy predictions and targets
    predictions = torch.randn(batch_size, num_classes)
    targets = torch.randint(0, num_classes, (batch_size,))
    
    # Compute metrics
    top_k_metrics = classification_metrics.compute_top_k_accuracy(predictions, targets)
    classification_metrics_dict = classification_metrics.compute_classification_metrics(predictions, targets)
    confidence_metrics = classification_metrics.compute_confidence_metrics(predictions, targets)
    entropy_metrics = classification_metrics.compute_entropy_metrics(predictions)
    
    print("Zero-shot Classification Metrics:")
    for metrics_dict in [top_k_metrics, classification_metrics_dict, confidence_metrics, entropy_metrics]:
        for key, value in metrics_dict.items():
            print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()







