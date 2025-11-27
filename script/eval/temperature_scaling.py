"""
Temperature Scaling for Cosine Similarity Smoothing

This module provides functionality to apply temperature scaling to cosine similarity
computations, which helps smooth the output distribution and improve knowledge distillation
performance. Temperature scaling is a technique that divides logits (or similarities) by
a temperature parameter T before applying softmax, making the distribution softer.

The implementation is refined from the Temperature Scaling folder's distillation loss
functions, focusing on applying temperature scaling to cosine similarity metrics.

Author: MemPrivacy-preserving Team
Date: 2024
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Union
import logging

logger = logging.getLogger(__name__)


class TemperatureScaling:
    """
    Temperature scaling calculator for cosine similarity smoothing.
    
    This class applies temperature scaling to cosine similarity values to create
    a softer distribution, which is beneficial for knowledge distillation.
    """
    
    def __init__(self, temperature: float = 4.0, device: Optional[str] = None):
        """
        Initialize the temperature scaling calculator.
        
        Args:
            temperature: Temperature parameter T. Higher values create softer distributions.
                       Typical values range from 1.0 to 10.0, with 4.0 being common.
            device: Device to run computations on ('cuda' or 'cpu').
                   If None, automatically detects CUDA availability.
        """
        self.temperature = temperature
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"TemperatureScaling initialized with T={temperature} on device: {self.device}")
    
    def apply_temperature_scaling(
        self,
        cosine_similarity: torch.Tensor,
        temperature: Optional[float] = None
    ) -> torch.Tensor:
        """
        Apply temperature scaling to cosine similarity values.
        
        The formula is: scaled_sim = cosine_similarity / T
        This creates a softer distribution when T > 1.
        
        Args:
            cosine_similarity: Cosine similarity tensor (can be any shape)
            temperature: Temperature parameter. If None, uses self.temperature.
        
        Returns:
            Temperature-scaled cosine similarity tensor
        """
        T = temperature if temperature is not None else self.temperature
        scaled_sim = cosine_similarity / T
        return scaled_sim
    
    def compute_temperature_scaled_similarity(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        temperature: Optional[float] = None,
        normalize: bool = True
    ) -> torch.Tensor:
        """
        Compute temperature-scaled cosine similarity between image and text features.
        
        This method first computes cosine similarity, then applies temperature scaling.
        
        Args:
            image_features: Image feature tensor of shape (batch_size, feature_dim)
            text_features: Text feature tensor of shape (batch_size, feature_dim)
            temperature: Temperature parameter. If None, uses self.temperature.
            normalize: Whether to normalize features before computing similarity.
        
        Returns:
            Temperature-scaled cosine similarity matrix of shape (batch_size, batch_size)
        """
        T = temperature if temperature is not None else self.temperature
        
        # Normalize features
        if normalize:
            image_features = F.normalize(image_features, dim=-1)
            text_features = F.normalize(text_features, dim=-1)
        
        # Compute cosine similarity
        cosine_sim = image_features @ text_features.t()
        
        # Apply temperature scaling
        scaled_sim = cosine_sim / T
        
        return scaled_sim
    
    def compute_softmax_similarity(
        self,
        cosine_similarity: torch.Tensor,
        temperature: Optional[float] = None,
        dim: int = -1
    ) -> torch.Tensor:
        """
        Apply temperature scaling and softmax to cosine similarity.
        
        This creates a probability distribution over similarities, which is useful
        for knowledge distillation. The formula is:
        softmax_sim = softmax(cosine_similarity / T)
        
        Args:
            cosine_similarity: Cosine similarity tensor
            temperature: Temperature parameter. If None, uses self.temperature.
            dim: Dimension along which to apply softmax
        
        Returns:
            Softmax probability distribution over similarities
        """
        T = temperature if temperature is not None else self.temperature
        scaled_sim = cosine_similarity / T
        softmax_sim = F.softmax(scaled_sim, dim=dim)
        return softmax_sim
    
    def compute_log_softmax_similarity(
        self,
        cosine_similarity: torch.Tensor,
        temperature: Optional[float] = None,
        dim: int = -1
    ) -> torch.Tensor:
        """
        Apply temperature scaling and log_softmax to cosine similarity.
        
        This is useful for computing KL divergence loss in knowledge distillation.
        The formula is: log_softmax_sim = log_softmax(cosine_similarity / T)
        
        Args:
            cosine_similarity: Cosine similarity tensor
            temperature: Temperature parameter. If None, uses self.temperature.
            dim: Dimension along which to apply log_softmax
        
        Returns:
            Log-softmax probability distribution over similarities
        """
        T = temperature if temperature is not None else self.temperature
        scaled_sim = cosine_similarity / T
        log_softmax_sim = F.log_softmax(scaled_sim, dim=dim)
        return log_softmax_sim
    
    def compute_temperature_scaled_stats(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        temperature: Optional[float] = None,
        normalize: bool = True
    ) -> Dict[str, float]:
        """
        Compute statistics for temperature-scaled cosine similarity.
        
        This method computes various statistics about temperature-scaled similarity,
        including both raw and softmax distributions.
        
        Args:
            image_features: Image feature tensor of shape (batch_size, feature_dim)
            text_features: Text feature tensor of shape (batch_size, feature_dim)
            temperature: Temperature parameter. If None, uses self.temperature.
            normalize: Whether to normalize features before computing similarity.
        
        Returns:
            Dictionary containing temperature-scaled similarity statistics
        """
        T = temperature if temperature is not None else self.temperature
        
        # Normalize features
        if normalize:
            image_features = F.normalize(image_features, dim=-1)
            text_features = F.normalize(text_features, dim=-1)
        
        # Compute cosine similarity
        cosine_sim = image_features @ text_features.t()
        
        # Apply temperature scaling
        scaled_sim = cosine_sim / T
        
        # Compute softmax distribution
        softmax_sim = F.softmax(scaled_sim, dim=-1)
        
        batch_size = cosine_sim.shape[0]
        diagonal_indices = torch.arange(batch_size, device=cosine_sim.device)
        
        # Extract diagonal (matched pairs)
        matched_raw_sim = cosine_sim[diagonal_indices, diagonal_indices]
        matched_scaled_sim = scaled_sim[diagonal_indices, diagonal_indices]
        matched_softmax_sim = softmax_sim[diagonal_indices, diagonal_indices]
        
        # Extract off-diagonal (non-matched pairs)
        mask = torch.eye(batch_size, device=cosine_sim.device, dtype=torch.bool)
        off_diagonal_mask = ~mask
        non_matched_raw_sim = cosine_sim[off_diagonal_mask]
        non_matched_scaled_sim = scaled_sim[off_diagonal_mask]
        non_matched_softmax_sim = softmax_sim[off_diagonal_mask]
        
        # Compute statistics
        stats = {
            'temperature': T,
            'raw_mean_matched_sim': matched_raw_sim.mean().item(),
            'raw_mean_non_matched_sim': non_matched_raw_sim.mean().item(),
            'scaled_mean_matched_sim': matched_scaled_sim.mean().item(),
            'scaled_mean_non_matched_sim': non_matched_scaled_sim.mean().item(),
            'softmax_mean_matched_sim': matched_softmax_sim.mean().item(),
            'softmax_mean_non_matched_sim': non_matched_softmax_sim.mean().item(),
            'raw_std_matched_sim': matched_raw_sim.std().item(),
            'raw_std_non_matched_sim': non_matched_raw_sim.std().item(),
            'scaled_std_matched_sim': matched_scaled_sim.std().item(),
            'scaled_std_non_matched_sim': non_matched_scaled_sim.std().item(),
            'softmax_std_matched_sim': matched_softmax_sim.std().item(),
            'softmax_std_non_matched_sim': non_matched_softmax_sim.std().item(),
        }
        
        return stats
    
    def compute_teacher_student_temperature_stats(
        self,
        student_image_features: torch.Tensor,
        student_text_features: torch.Tensor,
        teacher_image_features: torch.Tensor,
        teacher_text_features: torch.Tensor,
        temperature: Optional[float] = None,
        normalize: bool = True
    ) -> Dict[str, float]:
        """
        Compute temperature-scaled similarity statistics for teacher and student models.
        
        This method is particularly useful for knowledge distillation evaluation,
        comparing how temperature scaling affects teacher and student feature alignments.
        
        Args:
            student_image_features: Student image features (batch_size, feature_dim)
            student_text_features: Student text features (batch_size, feature_dim)
            teacher_image_features: Teacher image features (batch_size, feature_dim)
            teacher_text_features: Teacher text features (batch_size, feature_dim)
            temperature: Temperature parameter. If None, uses self.temperature.
            normalize: Whether to normalize features before computing similarity.
        
        Returns:
            Dictionary containing teacher-student temperature-scaled similarity metrics
        """
        T = temperature if temperature is not None else self.temperature
        
        # Compute student statistics
        student_stats = self.compute_temperature_scaled_stats(
            student_image_features, student_text_features, temperature=T, normalize=normalize
        )
        
        # Compute teacher statistics
        teacher_stats = self.compute_temperature_scaled_stats(
            teacher_image_features, teacher_text_features, temperature=T, normalize=normalize
        )
        
        # Combine statistics
        stats = {
            'temperature': T,
            'student_raw_mean_matched': student_stats['raw_mean_matched_sim'],
            'teacher_raw_mean_matched': teacher_stats['raw_mean_matched_sim'],
            'student_scaled_mean_matched': student_stats['scaled_mean_matched_sim'],
            'teacher_scaled_mean_matched': teacher_stats['scaled_mean_matched_sim'],
            'student_softmax_mean_matched': student_stats['softmax_mean_matched_sim'],
            'teacher_softmax_mean_matched': teacher_stats['softmax_mean_matched_sim'],
            'student_raw_mean_non_matched': student_stats['raw_mean_non_matched_sim'],
            'teacher_raw_mean_non_matched': teacher_stats['raw_mean_non_matched_sim'],
            'student_scaled_mean_non_matched': student_stats['scaled_mean_non_matched_sim'],
            'teacher_scaled_mean_non_matched': teacher_stats['scaled_mean_non_matched_sim'],
            'student_softmax_mean_non_matched': student_stats['softmax_mean_non_matched_sim'],
            'teacher_softmax_mean_non_matched': teacher_stats['softmax_mean_non_matched_sim'],
            'raw_sim_gap_matched': teacher_stats['raw_mean_matched_sim'] - student_stats['raw_mean_matched_sim'],
            'scaled_sim_gap_matched': teacher_stats['scaled_mean_matched_sim'] - student_stats['scaled_mean_matched_sim'],
            'softmax_sim_gap_matched': teacher_stats['softmax_mean_matched_sim'] - student_stats['softmax_mean_matched_sim'],
        }
        
        return stats
    
    def set_temperature(self, temperature: float):
        """
        Update the temperature parameter.
        
        Args:
            temperature: New temperature value
        """
        self.temperature = temperature
        logger.info(f"Temperature updated to T={temperature}")


def apply_temperature_scaling_simple(
    cosine_similarity: torch.Tensor,
    temperature: float = 4.0
) -> torch.Tensor:
    """
    Simple utility function to apply temperature scaling to cosine similarity.
    
    This is a convenience function for quick temperature scaling without
    instantiating the TemperatureScaling class.
    
    Args:
        cosine_similarity: Cosine similarity tensor
        temperature: Temperature parameter T
    
    Returns:
        Temperature-scaled cosine similarity tensor
    """
    return cosine_similarity / temperature


