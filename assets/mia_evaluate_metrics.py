"""
Membership Inference Attack (MIA) Evaluation Metrics

This module provides comprehensive metrics calculation for membership inference
attack evaluation, including AUC, accuracy, TPR@FPR, and other attack performance metrics.
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union, Any
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, precision_recall_curve
)
import logging
import os
from datetime import datetime
from tqdm import tqdm

logger = logging.getLogger(__name__)


class MIAEvaluateMetrics:
    """
    Membership Inference Attack Evaluation Metrics Calculator.
    
    This class provides methods to compute various metrics for evaluating
    membership inference attack performance and privacy protection effectiveness.
    """
    
    def __init__(self, device: str = 'cuda'):
        """
        Initialize the MIA Evaluation Metrics calculator.
        
        Args:
            device: Device to run computations on
        """
        self.device = device
        self.results_dir = "[path/to/MemPrivacy-preserving/]results/attack_results"
        os.makedirs(self.results_dir, exist_ok=True)
    
    def compute_auc_metrics(
        self,
        true_labels: np.ndarray,
        attack_probabilities: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute AUC (Area Under Curve) metrics.
        
        Args:
            true_labels: True membership labels (0 for non-member, 1 for member)
            attack_probabilities: Attack model probabilities
            
        Returns:
            Dictionary containing AUC metrics
        """
        metrics = {}
        
        # ROC AUC
        try:
            roc_auc = roc_auc_score(true_labels, attack_probabilities)
            metrics['auc'] = roc_auc
        except ValueError:
            metrics['auc'] = 0.0
            logger.warning("Could not compute ROC AUC - possibly only one class present")
        
        # Precision-Recall AUC
        try:
            pr_auc = average_precision_score(true_labels, attack_probabilities)
            metrics['pr_auc'] = pr_auc
        except ValueError:
            metrics['pr_auc'] = 0.0
            logger.warning("Could not compute PR AUC - possibly only one class present")
        
        return metrics
    
    def compute_accuracy_metrics(
        self,
        true_labels: np.ndarray,
        attack_predictions: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute accuracy-based metrics.
        
        Args:
            true_labels: True membership labels
            attack_predictions: Attack model predictions
            
        Returns:
            Dictionary containing accuracy metrics
        """
        metrics = {}
        
        # Overall accuracy
        accuracy = accuracy_score(true_labels, attack_predictions)
        metrics['accuracy'] = accuracy
        
        # Precision, Recall, F1-Score
        precision = precision_score(true_labels, attack_predictions, zero_division=0)
        recall = recall_score(true_labels, attack_predictions, zero_division=0)
        f1 = f1_score(true_labels, attack_predictions, zero_division=0)
        
        metrics['precision'] = precision
        metrics['recall'] = recall
        metrics['f1_score'] = f1
        
        # Balanced accuracy
        tn, fp, fn, tp = confusion_matrix(true_labels, attack_predictions).ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        balanced_accuracy = (sensitivity + specificity) / 2
        
        metrics['balanced_accuracy'] = balanced_accuracy
        metrics['sensitivity'] = sensitivity
        metrics['specificity'] = specificity
        
        return metrics
    
    def compute_tpr_at_fpr(
        self,
        true_labels: np.ndarray,
        attack_probabilities: np.ndarray,
        fpr_values: List[float] = [0.01, 0.05, 0.1, 0.2]
    ) -> Dict[str, float]:
        """
        Compute True Positive Rate (TPR) at specific False Positive Rate (FPR) values.
        
        Args:
            true_labels: True membership labels
            attack_probabilities: Attack model probabilities
            fpr_values: List of FPR values to compute TPR at
            
        Returns:
            Dictionary containing TPR@FPR metrics
        """
        metrics = {}
        
        try:
            # Compute ROC curve
            fpr, tpr, thresholds = roc_curve(true_labels, attack_probabilities)
            
            for fpr_target in fpr_values:
                # Find the threshold where FPR is closest to target
                fpr_idx = np.argmin(np.abs(fpr - fpr_target))
                tpr_at_fpr = tpr[fpr_idx]
                threshold_at_fpr = thresholds[fpr_idx]
                
                metrics[f'tpr_at_{int(fpr_target*100)}%_fpr'] = tpr_at_fpr
                metrics[f'threshold_at_{int(fpr_target*100)}%_fpr'] = threshold_at_fpr
        
        except ValueError:
            logger.warning("Could not compute TPR@FPR - possibly only one class present")
            for fpr_target in fpr_values:
                metrics[f'tpr_at_{int(fpr_target*100)}%_fpr'] = 0.0
                metrics[f'threshold_at_{int(fpr_target*100)}%_fpr'] = 0.0
        
        return metrics
    
    def compute_precision_recall_metrics(
        self,
        true_labels: np.ndarray,
        attack_probabilities: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute precision-recall curve metrics.
        
        Args:
            true_labels: True membership labels
            attack_probabilities: Attack model probabilities
            
        Returns:
            Dictionary containing precision-recall metrics
        """
        metrics = {}
        
        try:
            # Compute precision-recall curve
            precision, recall, thresholds = precision_recall_curve(true_labels, attack_probabilities)
            
            # Find optimal threshold (maximize F1-score)
            f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)
            optimal_idx = np.argmax(f1_scores)
            
            metrics['optimal_precision'] = precision[optimal_idx]
            metrics['optimal_recall'] = recall[optimal_idx]
            metrics['optimal_f1'] = f1_scores[optimal_idx]
            metrics['optimal_threshold'] = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.0
            
            # Precision at different recall levels
            recall_targets = [0.1, 0.3, 0.5, 0.7, 0.9]
            for recall_target in recall_targets:
                recall_idx = np.argmin(np.abs(recall - recall_target))
                precision_at_recall = precision[recall_idx]
                metrics[f'precision_at_{int(recall_target*100)}%_recall'] = precision_at_recall
        
        except ValueError:
            logger.warning("Could not compute precision-recall metrics - possibly only one class present")
            metrics['optimal_precision'] = 0.0
            metrics['optimal_recall'] = 0.0
            metrics['optimal_f1'] = 0.0
            metrics['optimal_threshold'] = 0.0
            
            for recall_target in [0.1, 0.3, 0.5, 0.7, 0.9]:
                metrics[f'precision_at_{int(recall_target*100)}%_recall'] = 0.0
        
        return metrics
    
    def compute_confidence_metrics(
        self,
        true_labels: np.ndarray,
        attack_probabilities: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute confidence-based metrics.
        
        Args:
            true_labels: True membership labels
            attack_probabilities: Attack model probabilities
            
        Returns:
            Dictionary containing confidence metrics
        """
        metrics = {}
        
        # Overall confidence statistics
        metrics['mean_confidence'] = np.mean(attack_probabilities)
        metrics['std_confidence'] = np.std(attack_probabilities)
        metrics['min_confidence'] = np.min(attack_probabilities)
        metrics['max_confidence'] = np.max(attack_probabilities)
        
        # Confidence for correct predictions
        correct_predictions = (attack_probabilities > 0.5) == true_labels
        if np.sum(correct_predictions) > 0:
            correct_confidences = attack_probabilities[correct_predictions]
            metrics['mean_confidence_correct'] = np.mean(correct_confidences)
            metrics['std_confidence_correct'] = np.std(correct_confidences)
        else:
            metrics['mean_confidence_correct'] = 0.0
            metrics['std_confidence_correct'] = 0.0
        
        # Confidence for incorrect predictions
        incorrect_predictions = ~correct_predictions
        if np.sum(incorrect_predictions) > 0:
            incorrect_confidences = attack_probabilities[incorrect_predictions]
            metrics['mean_confidence_incorrect'] = np.mean(incorrect_confidences)
            metrics['std_confidence_incorrect'] = np.std(incorrect_confidences)
        else:
            metrics['mean_confidence_incorrect'] = 0.0
            metrics['std_confidence_incorrect'] = 0.0
        
        # Confidence gap
        if np.sum(correct_predictions) > 0 and np.sum(incorrect_predictions) > 0:
            metrics['confidence_gap'] = metrics['mean_confidence_correct'] - metrics['mean_confidence_incorrect']
        else:
            metrics['confidence_gap'] = 0.0
        
        return metrics
    
    def compute_privacy_protection_metrics(
        self,
        attack_metrics: Dict[str, float]
    ) -> Dict[str, float]:
        """
        Compute privacy protection effectiveness metrics.
        
        Args:
            attack_metrics: Dictionary containing attack performance metrics
            
        Returns:
            Dictionary containing privacy protection metrics
        """
        metrics = {}
        
        # Privacy protection based on attack accuracy
        attack_accuracy = attack_metrics.get('accuracy', 0.0)
        metrics['privacy_protection_accuracy'] = 1.0 - attack_accuracy
        
        # Privacy protection based on attack AUC
        attack_auc = attack_metrics.get('auc', 0.0)
        metrics['privacy_protection_auc'] = 1.0 - attack_auc
        
        # Privacy protection based on attack F1-score
        attack_f1 = attack_metrics.get('f1_score', 0.0)
        metrics['privacy_protection_f1'] = 1.0 - attack_f1
        
        # Defense effectiveness (higher is better)
        metrics['defense_effectiveness'] = metrics['privacy_protection_auc']
        
        return metrics
    
    def compute_attack_statistics(
        self,
        true_labels: np.ndarray,
        attack_probabilities: np.ndarray,
        attack_predictions: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute attack statistics and distribution metrics.
        
        Args:
            true_labels: True membership labels
            attack_probabilities: Attack model probabilities
            attack_predictions: Attack model predictions
            
        Returns:
            Dictionary containing attack statistics
        """
        metrics = {}
        
        # Dataset statistics
        num_members = np.sum(true_labels == 1)
        num_non_members = np.sum(true_labels == 0)
        total_samples = len(true_labels)
        
        metrics['num_members'] = int(num_members)
        metrics['num_non_members'] = int(num_non_members)
        metrics['total_samples'] = int(total_samples)
        metrics['member_ratio'] = num_members / total_samples if total_samples > 0 else 0.0
        
        # Prediction statistics
        num_predicted_members = np.sum(attack_predictions == 1)
        num_predicted_non_members = np.sum(attack_predictions == 0)
        
        metrics['num_predicted_members'] = int(num_predicted_members)
        metrics['num_predicted_non_members'] = int(num_predicted_non_members)
        metrics['predicted_member_ratio'] = num_predicted_members / total_samples if total_samples > 0 else 0.0
        
        # Probability distribution statistics
        member_probs = attack_probabilities[true_labels == 1]
        non_member_probs = attack_probabilities[true_labels == 0]
        
        if len(member_probs) > 0:
            metrics['mean_member_probability'] = np.mean(member_probs)
            metrics['std_member_probability'] = np.std(member_probs)
            metrics['min_member_probability'] = np.min(member_probs)
            metrics['max_member_probability'] = np.max(member_probs)
        else:
            metrics['mean_member_probability'] = 0.0
            metrics['std_member_probability'] = 0.0
            metrics['min_member_probability'] = 0.0
            metrics['max_member_probability'] = 0.0
        
        if len(non_member_probs) > 0:
            metrics['mean_non_member_probability'] = np.mean(non_member_probs)
            metrics['std_non_member_probability'] = np.std(non_member_probs)
            metrics['min_non_member_probability'] = np.min(non_member_probs)
            metrics['max_non_member_probability'] = np.max(non_member_probs)
        else:
            metrics['mean_non_member_probability'] = 0.0
            metrics['std_non_member_probability'] = 0.0
            metrics['min_non_member_probability'] = 0.0
            metrics['max_non_member_probability'] = 0.0
        
        # Probability gap
        if len(member_probs) > 0 and len(non_member_probs) > 0:
            metrics['probability_gap'] = np.mean(member_probs) - np.mean(non_member_probs)
        else:
            metrics['probability_gap'] = 0.0
        
        return metrics
    
    def compute_comprehensive_mia_metrics(
        self,
        true_labels: np.ndarray,
        attack_probabilities: np.ndarray,
        attack_predictions: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Compute comprehensive MIA evaluation metrics.
        
        Args:
            true_labels: True membership labels
            attack_probabilities: Attack model probabilities
            attack_predictions: Optional attack model predictions
            
        Returns:
            Dictionary containing all MIA metrics
        """
        if attack_predictions is None:
            attack_predictions = (attack_probabilities > 0.5).astype(int)
        
        metrics = {}
        
        # AUC metrics
        auc_metrics = self.compute_auc_metrics(true_labels, attack_probabilities)
        metrics.update(auc_metrics)
        
        # Accuracy metrics
        accuracy_metrics = self.compute_accuracy_metrics(true_labels, attack_predictions)
        metrics.update(accuracy_metrics)
        
        # TPR@FPR metrics
        tpr_fpr_metrics = self.compute_tpr_at_fpr(true_labels, attack_probabilities)
        metrics.update(tpr_fpr_metrics)
        
        # Precision-recall metrics
        pr_metrics = self.compute_precision_recall_metrics(true_labels, attack_probabilities)
        metrics.update(pr_metrics)
        
        # Confidence metrics
        confidence_metrics = self.compute_confidence_metrics(true_labels, attack_probabilities)
        metrics.update(confidence_metrics)
        
        # Privacy protection metrics
        privacy_metrics = self.compute_privacy_protection_metrics(metrics)
        metrics.update(privacy_metrics)
        
        # Attack statistics
        stats_metrics = self.compute_attack_statistics(true_labels, attack_probabilities, attack_predictions)
        metrics.update(stats_metrics)
        
        return metrics
    
    def evaluate_mia_attack(
        self,
        attack_model: Any,
        target_model: torch.nn.Module,
        member_dataloader: torch.utils.data.DataLoader,
        non_member_dataloader: torch.utils.data.DataLoader,
        experiment_name: str = "mia_attack_evaluation",
        feature_extractor: Optional[callable] = None
    ) -> Dict[str, float]:
        """
        Comprehensive evaluation of MIA attack.
        
        Args:
            attack_model: Trained attack model
            target_model: Target model to attack
            member_dataloader: DataLoader for member samples
            non_member_dataloader: DataLoader for non-member samples
            experiment_name: Name of the experiment
            feature_extractor: Optional function to extract features
            
        Returns:
            Dictionary containing all evaluation metrics
        """
        target_model.eval()
        
        # Extract features and labels
        member_features, member_labels = self._extract_features(
            target_model, member_dataloader, feature_extractor, is_member=True
        )
        non_member_features, non_member_labels = self._extract_features(
            target_model, non_member_dataloader, feature_extractor, is_member=False
        )
        
        # Combine features and labels
        all_features = np.vstack([member_features, non_member_features])
        all_labels = np.hstack([member_labels, non_member_labels])
        
        # Make predictions
        if hasattr(attack_model, 'predict_proba'):
            attack_probabilities = attack_model.predict_proba(all_features)[:, 1]
        else:
            attack_probabilities = attack_model.predict(all_features).astype(float)
        
        attack_predictions = (attack_probabilities > 0.5).astype(int)
        
        # Compute comprehensive metrics
        metrics = self.compute_comprehensive_mia_metrics(
            all_labels, attack_probabilities, attack_predictions
        )
        
        # Add experiment information
        metrics['experiment_name'] = experiment_name
        
        # Save metrics
        self.save_metrics_to_excel(metrics, experiment_name=experiment_name)
        
        return metrics
    
    def _extract_features(
        self,
        target_model: torch.nn.Module,
        dataloader: torch.utils.data.DataLoader,
        feature_extractor: Optional[callable],
        is_member: bool
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract features from the target model.
        
        Args:
            target_model: Target model
            dataloader: DataLoader containing samples
            feature_extractor: Optional function to extract features
            is_member: Whether samples are members or not
            
        Returns:
            Tuple of (features, labels)
        """
        features_list = []
        labels_list = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc=f"Extracting {'member' if is_member else 'non-member'} features"):
                if isinstance(batch, (list, tuple)):
                    images, texts = batch[0], batch[1] if len(batch) > 1 else None
                else:
                    images = batch
                    texts = None
                
                images = images.to(self.device)
                if texts is not None:
                    texts = texts.to(self.device)
                
                if feature_extractor is not None:
                    features = feature_extractor(target_model, images, texts)
                else:
                    features = self._default_feature_extraction(target_model, images, texts)
                
                features_list.append(features.cpu().numpy())
                labels_list.extend([1 if is_member else 0] * len(images))
        
        features = np.vstack(features_list)
        labels = np.array(labels_list)
        
        return features, labels
    
    def _default_feature_extraction(
        self,
        model: torch.nn.Module,
        images: torch.Tensor,
        texts: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """
        Default feature extraction for MIA attacks.
        
        Args:
            model: Target model
            images: Input images
            texts: Optional input texts
            
        Returns:
            Extracted features
        """
        # Extract image features
        image_features = model.encode_image(images)
        image_features = F.normalize(image_features, dim=-1)
        
        if texts is not None:
            # Extract text features
            text_features = model.encode_text(texts)
            text_features = F.normalize(text_features, dim=-1)
            
            # Combine features
            features = torch.cat([image_features, text_features], dim=-1)
        else:
            features = image_features
        
        return features
    
    def save_metrics_to_excel(
        self,
        metrics: Dict[str, float],
        filename: Optional[str] = None,
        experiment_name: str = "mia_attack"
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
        df.to_excel(filepath, index=False, sheet_name='MIA_Attack_Metrics')
        
        logger.info(f"MIA attack metrics saved to: {filepath}")
        return filepath
    
    def compare_attacks(
        self,
        attack_results: Dict[str, Dict[str, float]],
        experiment_name: str = "attack_comparison"
    ) -> pd.DataFrame:
        """
        Compare multiple attack results.
        
        Args:
            attack_results: Dictionary of attack names to metrics
            experiment_name: Name of the experiment
            
        Returns:
            DataFrame containing comparison results
        """
        comparison_data = []
        for attack_name, metrics in attack_results.items():
            for metric_name, value in metrics.items():
                if isinstance(value, (int, float)):
                    comparison_data.append({
                        'Attack': attack_name,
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
        comparison_df.to_excel(comparison_filepath, index=False, sheet_name='Attack_Comparison')
        
        logger.info(f"Attack comparison saved to: {comparison_filepath}")
        
        return comparison_df


def main():
    """Example usage of MIAEvaluateMetrics."""
    # Initialize metrics calculator
    mia_metrics = MIAEvaluateMetrics()
    
    # Example usage with dummy data
    num_samples = 1000
    num_members = 500
    
    # Create dummy labels and probabilities
    true_labels = np.concatenate([
        np.ones(num_members),
        np.zeros(num_samples - num_members)
    ])
    
    # Create realistic attack probabilities
    member_probs = np.random.beta(2, 1, num_members)  # Higher probabilities for members
    non_member_probs = np.random.beta(1, 2, num_samples - num_members)  # Lower probabilities for non-members
    attack_probabilities = np.concatenate([member_probs, non_member_probs])
    
    # Compute comprehensive metrics
    metrics = mia_metrics.compute_comprehensive_mia_metrics(true_labels, attack_probabilities)
    
    print("MIA Attack Metrics:")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    
    # Save metrics
    mia_metrics.save_metrics_to_excel(metrics, experiment_name="example_mia_attack")


if __name__ == "__main__":
    main()







