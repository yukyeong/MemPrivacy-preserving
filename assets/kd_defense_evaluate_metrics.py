"""
Knowledge Distillation Defense Evaluation Metrics

This module provides comprehensive metrics calculation for knowledge distillation
defense evaluation, including mia_attacks specific metrics and distillation quality
assessment.
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union, Any
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)
import logging
import os
from datetime import datetime

logger = logging.getLogger(__name__)


class KDDefenseMetrics:
    """
    Knowledge Distillation Defense Evaluation Metrics Calculator.
    
    This class provides methods to compute various metrics for evaluating
    knowledge distillation defense effectiveness against membership inference attacks.
    """
    
    def __init__(self, device: str = 'cuda'):
        """
        Initialize the KD Defense Metrics calculator.
        
        Args:
            device: Device to run computations on
        """
        self.device = device
        self.results_dir = "[path/to/MemPrivacy-preserving/]results/defense_results"
        os.makedirs(self.results_dir, exist_ok=True)
    
    def compute_cosine_similarity_metrics(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        temperature: float = 1.0
    ) -> Dict[str, float]:
        """
        Compute cosine similarity metrics between image and text features.
        
        Args:
            image_features: Image feature embeddings [batch_size, feature_dim]
            text_features: Text feature embeddings [batch_size, feature_dim]
            temperature: Temperature scaling parameter
            
        Returns:
            Dictionary containing cosine similarity metrics
        """
        # Normalize features
        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        
        # Compute cosine similarity matrix
        similarity_matrix = torch.matmul(image_features, text_features.T)
        
        # Apply temperature scaling
        similarity_matrix_scaled = similarity_matrix / temperature
        
        # Compute diagonal similarities (matching pairs)
        cs_2 = torch.diagonal(similarity_matrix_scaled)
        
        # Compute off-diagonal similarities (non-matching pairs)
        mask = torch.eye(similarity_matrix.size(0), device=similarity_matrix.device).bool()
        off_diagonal_similarities = similarity_matrix_scaled[~mask]
        
        metrics = {
            'mean_cosine_similarity': cs_2.mean().item(),
            'std_cosine_similarity': cs_2.std().item(),
            'min_cosine_similarity': cs_2.min().item(),
            'max_cosine_similarity': cs_2.max().item(),
            'mean_off_diagonal_similarity': off_diagonal_similarities.mean().item(),
            'std_off_diagonal_similarity': off_diagonal_similarities.std().item(),
            'similarity_gap': (cs_2.mean() - off_diagonal_similarities.mean()).item()
        }
        
        return metrics
    
    def compute_feature_alignment_metrics(
        self,
        teacher_features: Dict[str, torch.Tensor],
        student_features: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        """
        Compute feature alignment quality between teacher and student models.
        
        Args:
            teacher_features: Dictionary containing teacher model features
            student_features: Dictionary containing student model features
            
        Returns:
            Dictionary containing feature alignment metrics
        """
        metrics = {}
        
        # Image feature alignment
        if 'image_features' in teacher_features and 'image_features' in student_features:
            teacher_img = teacher_features['image_features']
            student_img = student_features['image_features']
            
            # MSE loss
            img_mse = F.mse_loss(student_img, teacher_img)
            metrics['image_feature_mse'] = img_mse.item()
            
            # Cosine similarity
            teacher_img_norm = F.normalize(teacher_img, dim=-1)
            student_img_norm = F.normalize(student_img, dim=-1)
            img_cosine_sim = F.cosine_similarity(teacher_img_norm, student_img_norm, dim=-1)
            metrics['image_feature_cosine_similarity'] = img_cosine_sim.mean().item()
            
            # Feature correlation
            teacher_img_flat = teacher_img.view(teacher_img.size(0), -1)
            student_img_flat = student_img.view(student_img.size(0), -1)
            img_correlation = torch.corrcoef(torch.stack([
                teacher_img_flat.mean(dim=0), 
                student_img_flat.mean(dim=0)
            ]))[0, 1]
            metrics['image_feature_correlation'] = img_correlation.item()
        
        # Text feature alignment
        if 'text_features' in teacher_features and 'text_features' in student_features:
            teacher_txt = teacher_features['text_features']
            student_txt = student_features['text_features']
            
            # MSE loss
            txt_mse = F.mse_loss(student_txt, teacher_txt)
            metrics['text_feature_mse'] = txt_mse.item()
            
            # Cosine similarity
            teacher_txt_norm = F.normalize(teacher_txt, dim=-1)
            student_txt_norm = F.normalize(student_txt, dim=-1)
            txt_cosine_sim = F.cosine_similarity(teacher_txt_norm, student_txt_norm, dim=-1)
            metrics['text_feature_cosine_similarity'] = txt_cosine_sim.mean().item()
            
            # Feature correlation
            teacher_txt_flat = teacher_txt.view(teacher_txt.size(0), -1)
            student_txt_flat = student_txt.view(student_txt.size(0), -1)
            txt_correlation = torch.corrcoef(torch.stack([
                teacher_txt_flat.mean(dim=0), 
                student_txt_flat.mean(dim=0)
            ]))[0, 1]
            metrics['text_feature_correlation'] = txt_correlation.item()
        
        return metrics
    
    def compute_temperature_scaling_metrics(
        self,
        logits: torch.Tensor,
        temperature: float = 4.0
    ) -> Dict[str, float]:
        """
        Compute temperature scaling metrics for output probability smoothing.
        
        Args:
            logits: Model output logits
            temperature: Temperature scaling parameter
            
        Returns:
            Dictionary containing temperature scaling metrics
        """
        # Apply temperature scaling
        scaled_logits = logits / temperature
        probabilities = F.softmax(scaled_logits, dim=-1)
        
        # Compute entropy (measure of uncertainty)
        entropy = -torch.sum(probabilities * torch.log(probabilities + 1e-8), dim=-1)
        
        # Compute confidence (max probability)
        confidence = torch.max(probabilities, dim=-1)[0]
        
        # Compute probability distribution statistics
        prob_std = torch.std(probabilities, dim=-1)
        
        metrics = {
            'mean_entropy': entropy.mean().item(),
            'std_entropy': entropy.std().item(),
            'mean_confidence': confidence.mean().item(),
            'std_confidence': confidence.std().item(),
            'mean_probability_std': prob_std.mean().item(),
            'temperature': temperature
        }
        
        return metrics
    
    def compute_similarity_threshold_metrics(
        self,
        similarities: np.ndarray,
        labels: np.ndarray,
        hyper_lambda: float = 1.0
    ) -> Dict[str, float]:
        """
        Compute dynamic threshold metrics based on statistical distribution.
        
        Args:
            similarities: Similarity scores
            labels: Binary labels (0 for non-member, 1 for member)
            hyper_lambda: Hyperparameter for threshold calculation
            
        Returns:
            Dictionary containing threshold metrics
        """
        # Separate member and non-member similarities
        member_similarities = similarities[labels == 1]
        non_member_similarities = similarities[labels == 0]
        
        if len(non_member_similarities) > 0:
            # Compute dynamic threshold
            train_threshold = np.mean(non_member_similarities) + hyper_lambda * np.std(non_member_similarities)
            
            # Compute threshold-based predictions
            predictions = (similarities > train_threshold).astype(int)
            
            # Compute metrics
            accuracy = accuracy_score(labels, predictions)
            precision = precision_score(labels, predictions, zero_division=0)
            recall = recall_score(labels, predictions, zero_division=0)
            f1 = f1_score(labels, predictions, zero_division=0)
            
            metrics = {
                'dynamic_threshold': train_threshold,
                'threshold_accuracy': accuracy,
                'threshold_precision': precision,
                'threshold_recall': recall,
                'threshold_f1': f1,
                'member_similarity_mean': np.mean(member_similarities),
                'member_similarity_std': np.std(member_similarities),
                'non_member_similarity_mean': np.mean(non_member_similarities),
                'non_member_similarity_std': np.std(non_member_similarities),
                'hyper_lambda': hyper_lambda
            }
        else:
            metrics = {
                'dynamic_threshold': 0.0,
                'threshold_accuracy': 0.0,
                'threshold_precision': 0.0,
                'threshold_recall': 0.0,
                'threshold_f1': 0.0,
                'member_similarity_mean': np.mean(member_similarities),
                'member_similarity_std': np.std(member_similarities),
                'non_member_similarity_mean': 0.0,
                'non_member_similarity_std': 0.0,
                'hyper_lambda': hyper_lambda
            }
        
        return metrics
    
    def compute_kl_divergence_loss(
        self,
        teacher_outputs: torch.Tensor,
        student_outputs: torch.Tensor,
        temperature: float = 4.0
    ) -> Dict[str, float]:
        """
        Compute KL divergence loss between teacher and student outputs.
        
        Args:
            teacher_outputs: Teacher model outputs (logits)
            student_outputs: Student model outputs (logits)
            temperature: Temperature for softmax
            
        Returns:
            Dictionary containing KL divergence metrics
        """
        # Apply temperature scaling and softmax
        teacher_soft = F.softmax(teacher_outputs / temperature, dim=-1)
        student_log_soft = F.log_softmax(student_outputs / temperature, dim=-1)
        
        # Compute KL divergence
        kl_div = F.kl_div(student_log_soft, teacher_soft, reduction='batchmean')
        
        # Compute additional metrics
        teacher_entropy = -torch.sum(teacher_soft * torch.log(teacher_soft + 1e-8), dim=-1)
        student_entropy = -torch.sum(F.softmax(student_outputs / temperature, dim=-1) * 
                                   F.log_softmax(student_outputs / temperature, dim=-1), dim=-1)
        
        metrics = {
            'kl_divergence': kl_div.item(),
            'mean_teacher_entropy': teacher_entropy.mean().item(),
            'mean_student_entropy': student_entropy.mean().item(),
            'entropy_difference': (teacher_entropy.mean() - student_entropy.mean()).item(),
            'temperature': temperature
        }
        
        return metrics
    
    def compute_cross_entropy_loss(
        self,
        student_outputs: torch.Tensor,
        teacher_outputs: torch.Tensor,
        temperature: float = 4.0
    ) -> Dict[str, float]:
        """
        Compute cross-entropy loss between student and teacher probability distributions.
        
        Args:
            student_outputs: Student model outputs (logits)
            teacher_outputs: Teacher model outputs (logits)
            temperature: Temperature for softmax
            
        Returns:
            Dictionary containing cross-entropy metrics
        """
        # Apply temperature scaling and softmax
        teacher_soft = F.softmax(teacher_outputs / temperature, dim=-1)
        student_log_soft = F.log_softmax(student_outputs / temperature, dim=-1)
        
        # Compute cross-entropy loss
        ce_loss = -torch.sum(teacher_soft * student_log_soft, dim=-1).mean()
        
        # Compute additional metrics
        teacher_confidence = torch.max(teacher_soft, dim=-1)[0]
        student_confidence = torch.max(F.softmax(student_outputs / temperature, dim=-1), dim=-1)[0]
        
        metrics = {
            'cross_entropy_loss': ce_loss.item(),
            'mean_teacher_confidence': teacher_confidence.mean().item(),
            'mean_student_confidence': student_confidence.mean().item(),
            'confidence_difference': (teacher_confidence.mean() - student_confidence.mean()).item(),
            'temperature': temperature
        }
        
        return metrics
    
    def compute_average_loss_metrics(
        self,
        i2t_loss: torch.Tensor,
        t2i_loss: torch.Tensor
    ) -> Dict[str, float]:
        """
        Compute average loss metrics for image-to-text and text-to-image directions.
        
        Args:
            i2t_loss: Image-to-text contrastive loss
            t2i_loss: Text-to-image contrastive loss
            
        Returns:
            Dictionary containing average loss metrics
        """
        avg_loss = (i2t_loss + t2i_loss) / 2
        
        metrics = {
            'image_to_text_loss': i2t_loss.item(),
            'text_to_image_loss': t2i_loss.item(),
            'average_contrastive_loss': avg_loss.item(),
            'loss_ratio': (i2t_loss / t2i_loss).item() if t2i_loss.item() != 0 else float('inf')
        }
        
        return metrics
    
    def compute_task_loss_metrics(
        self,
        classification_loss: Optional[torch.Tensor] = None,
        retrieval_loss: Optional[torch.Tensor] = None
    ) -> Dict[str, float]:
        """
        Compute task-specific loss metrics.
        
        Args:
            classification_loss: Zero-shot classification task loss
            retrieval_loss: Zero-shot image-text retrieval task loss
            
        Returns:
            Dictionary containing task loss metrics
        """
        metrics = {}
        
        if classification_loss is not None:
            metrics['classification_task_loss'] = classification_loss.item()
        
        if retrieval_loss is not None:
            metrics['retrieval_task_loss'] = retrieval_loss.item()
        
        if classification_loss is not None and retrieval_loss is not None:
            metrics['total_task_loss'] = (classification_loss + retrieval_loss).item()
            metrics['task_loss_ratio'] = (classification_loss / retrieval_loss).item() if retrieval_loss.item() != 0 else float('inf')
        
        return metrics
    
    def compute_comprehensive_kd_metrics(
        self,
        teacher_outputs: Dict[str, torch.Tensor],
        student_outputs: Dict[str, torch.Tensor],
        labels: Optional[np.ndarray] = None,
        temperature: float = 4.0,
        hyper_lambda: float = 1.0
    ) -> Dict[str, float]:
        """
        Compute comprehensive knowledge distillation metrics.
        
        Args:
            teacher_outputs: Teacher model outputs dictionary
            student_outputs: Student model outputs dictionary
            labels: Optional labels for threshold computation
            temperature: Temperature scaling parameter
            hyper_lambda: Hyperparameter for threshold calculation
            
        Returns:
            Dictionary containing all KD metrics
        """
        all_metrics = {}
        
        # Cosine similarity metrics
        if 'image_features' in teacher_outputs and 'text_features' in teacher_outputs:
            cosine_metrics = self.compute_cosine_similarity_metrics(
                teacher_outputs['image_features'],
                teacher_outputs['text_features'],
                temperature
            )
            all_metrics.update({f'teacher_{k}': v for k, v in cosine_metrics.items()})
        
        if 'image_features' in student_outputs and 'text_features' in student_outputs:
            cosine_metrics = self.compute_cosine_similarity_metrics(
                student_outputs['image_features'],
                student_outputs['text_features'],
                temperature
            )
            all_metrics.update({f'student_{k}': v for k, v in cosine_metrics.items()})
        
        # Feature alignment metrics
        alignment_metrics = self.compute_feature_alignment_metrics(
            teacher_outputs, student_outputs
        )
        all_metrics.update(alignment_metrics)
        
        # Temperature scaling metrics
        if 'logits' in teacher_outputs:
            temp_metrics = self.compute_temperature_scaling_metrics(
                teacher_outputs['logits'], temperature
            )
            all_metrics.update({f'teacher_{k}': v for k, v in temp_metrics.items()})
        
        if 'logits' in student_outputs:
            temp_metrics = self.compute_temperature_scaling_metrics(
                student_outputs['logits'], temperature
            )
            all_metrics.update({f'student_{k}': v for k, v in temp_metrics.items()})
        
        # KL divergence and cross-entropy losses
        if 'logits' in teacher_outputs and 'logits' in student_outputs:
            kl_metrics = self.compute_kl_divergence_loss(
                teacher_outputs['logits'],
                student_outputs['logits'],
                temperature
            )
            all_metrics.update(kl_metrics)
            
            ce_metrics = self.compute_cross_entropy_loss(
                student_outputs['logits'],
                teacher_outputs['logits'],
                temperature
            )
            all_metrics.update(ce_metrics)
        
        # Average loss metrics
        if 'i2t_loss' in student_outputs and 't2i_loss' in student_outputs:
            avg_loss_metrics = self.compute_average_loss_metrics(
                student_outputs['i2t_loss'],
                student_outputs['t2i_loss']
            )
            all_metrics.update(avg_loss_metrics)
        
        # Task loss metrics
        task_loss_metrics = self.compute_task_loss_metrics(
            student_outputs.get('classification_loss'),
            student_outputs.get('retrieval_loss')
        )
        all_metrics.update(task_loss_metrics)
        
        # Similarity threshold metrics (if labels provided)
        if labels is not None and 'similarities' in student_outputs:
            threshold_metrics = self.compute_similarity_threshold_metrics(
                student_outputs['similarities'].cpu().numpy(),
                labels,
                hyper_lambda
            )
            all_metrics.update(threshold_metrics)
        
        return all_metrics
    
    def save_metrics_to_excel(
        self,
        metrics: Dict[str, float],
        filename: Optional[str] = None,
        experiment_name: str = "kd_defense_experiment"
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
        df.to_excel(filepath, index=False, sheet_name='KD_Defense_Metrics')
        
        logger.info(f"KD Defense metrics saved to: {filepath}")
        return filepath
    
    def evaluate_kd_defense(
        self,
        teacher_model: torch.nn.Module,
        student_model: torch.nn.Module,
        dataloader: torch.utils.data.DataLoader,
        experiment_name: str = "kd_defense_evaluation",
        temperature: float = 4.0,
        hyper_lambda: float = 1.0
    ) -> Dict[str, float]:
        """
        Comprehensive evaluation of knowledge distillation defense.
        
        Args:
            teacher_model: Teacher model
            student_model: Student model
            dataloader: DataLoader for evaluation
            experiment_name: Name of the experiment
            temperature: Temperature scaling parameter
            hyper_lambda: Hyperparameter for threshold calculation
            
        Returns:
            Dictionary containing all evaluation metrics
        """
        teacher_model.eval()
        student_model.eval()
        
        all_teacher_outputs = []
        all_student_outputs = []
        all_labels = []
        
        with torch.no_grad():
            for batch in dataloader:
                if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                    images, texts = batch[0], batch[1]
                    labels = batch[2] if len(batch) > 2 else None
                else:
                    images = batch
                    texts = None
                    labels = None
                
                images = images.to(self.device)
                if texts is not None:
                    texts = texts.to(self.device)
                
                # Get teacher outputs
                teacher_img_features = teacher_model.encode_image(images)
                teacher_txt_features = teacher_model.encode_text(texts) if texts is not None else None
                
                # Get student outputs
                student_img_features = student_model.encode_image(images)
                student_txt_features = student_model.encode_text(texts) if texts is not None else None
                
                # Compute similarities
                if teacher_txt_features is not None:
                    teacher_similarities = torch.matmul(
                        F.normalize(teacher_img_features, dim=-1),
                        F.normalize(teacher_txt_features, dim=-1).T
                    )
                else:
                    teacher_similarities = None
                
                if student_txt_features is not None:
                    student_similarities = torch.matmul(
                        F.normalize(student_img_features, dim=-1),
                        F.normalize(student_txt_features, dim=-1).T
                    )
                else:
                    student_similarities = None
                
                # Store outputs
                teacher_outputs = {
                    'image_features': teacher_img_features,
                    'text_features': teacher_txt_features,
                    'similarities': teacher_similarities
                }
                
                student_outputs = {
                    'image_features': student_img_features,
                    'text_features': student_txt_features,
                    'similarities': student_similarities
                }
                
                all_teacher_outputs.append(teacher_outputs)
                all_student_outputs.append(student_outputs)
                
                if labels is not None:
                    all_labels.extend(labels.cpu().numpy())
        
        # Compute comprehensive metrics
        metrics = self.compute_comprehensive_kd_metrics(
            all_teacher_outputs[0],  # Use first batch as example
            all_student_outputs[0],  # Use first batch as example
            np.array(all_labels) if all_labels else None,
            temperature,
            hyper_lambda
        )
        
        # Save metrics
        self.save_metrics_to_excel(metrics, experiment_name=experiment_name)
        
        return metrics


def main():
    """Example usage of KDDefenseMetrics."""
    # Initialize metrics calculator
    kd_metrics = KDDefenseMetrics()
    
    # Example usage with dummy data
    batch_size = 32
    feature_dim = 512
    
    # Create dummy teacher and student outputs
    teacher_outputs = {
        'image_features': torch.randn(batch_size, feature_dim),
        'text_features': torch.randn(batch_size, feature_dim),
        'logits': torch.randn(batch_size, 1000)
    }
    
    student_outputs = {
        'image_features': torch.randn(batch_size, feature_dim),
        'text_features': torch.randn(batch_size, feature_dim),
        'logits': torch.randn(batch_size, 1000),
        'i2t_loss': torch.tensor(0.5),
        't2i_loss': torch.tensor(0.6),
        'classification_loss': torch.tensor(0.3),
        'retrieval_loss': torch.tensor(0.4)
    }
    
    # Compute comprehensive metrics
    metrics = kd_metrics.compute_comprehensive_kd_metrics(
        teacher_outputs, student_outputs, temperature=4.0
    )
    
    print("KD Defense Metrics:")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    
    # Save metrics
    kd_metrics.save_metrics_to_excel(metrics, experiment_name="example_kd_defense")


if __name__ == "__main__":
    main()







