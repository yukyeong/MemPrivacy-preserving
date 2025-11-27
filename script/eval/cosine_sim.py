"""
Cosine Similarity Calculator for Image-Text Features

This module provides functionality to calculate cosine similarity between
image and text features extracted from CLIP models. It is used to evaluate
the alignment between visual and textual representations during knowledge
distillation training.

The implementation is refined from the MIA attack module's feature extraction
logic, focusing on cosine similarity computation for distillation evaluation.

Author: MemPrivacy-preserving Team
Date: 2024
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict, Union
import logging

logger = logging.getLogger(__name__)


class CosineSimilarityCalculator:
    """
    Calculator for cosine similarity between image and text features.
    
    This class provides methods to compute cosine similarity metrics
    for evaluating feature alignment in CLIP models during knowledge distillation.
    """
    
    def __init__(self, device: Optional[str] = None):
        """
        Initialize the cosine similarity calculator.
        
        Args:
            device: Device to run computations on ('cuda' or 'cpu').
                   If None, automatically detects CUDA availability.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"CosineSimilarityCalculator initialized on device: {self.device}")
    
    def compute_cosine_similarity(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        normalize: bool = True
    ) -> torch.Tensor:
        """
        Compute cosine similarity between image and text features.
        
        This method computes the cosine similarity matrix where each element
        (i, j) represents the cosine similarity between image i and text j.
        
        Args:
            image_features: Image feature tensor of shape (batch_size, feature_dim)
            text_features: Text feature tensor of shape (batch_size, feature_dim)
            normalize: Whether to normalize features before computing similarity.
                      If False, assumes features are already normalized.
        
        Returns:
            Cosine similarity matrix of shape (batch_size, batch_size)
        """
        if normalize:
            # Normalize features to unit vectors (L2 normalization)
            # This is consistent with the feature extraction in MIA attack module
            image_features = F.normalize(image_features, dim=-1)
            text_features = F.normalize(text_features, dim=-1)
        
        # Compute cosine similarity: for normalized vectors, dot product = cosine similarity
        # Shape: (batch_size, batch_size)
        cosine_sim = image_features @ text_features.t()
        
        return cosine_sim
    
    def compute_batch_cosine_similarity(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        normalize: bool = True
    ) -> Dict[str, float]:
        """
        Compute batch-level cosine similarity statistics.
        
        This method computes various statistics about cosine similarity
        between image and text features in a batch, including:
        - Mean diagonal similarity (matched pairs)
        - Mean off-diagonal similarity (non-matched pairs)
        - Max similarity
        - Min similarity
        
        Args:
            image_features: Image feature tensor of shape (batch_size, feature_dim)
            text_features: Text feature tensor of shape (batch_size, feature_dim)
            normalize: Whether to normalize features before computing similarity.
        
        Returns:
            Dictionary containing cosine similarity statistics
        """
        cosine_sim_matrix = self.compute_cosine_similarity(
            image_features, text_features, normalize=normalize
        )
        
        batch_size = cosine_sim_matrix.shape[0]
        
        # Extract diagonal (matched image-text pairs)
        diagonal_indices = torch.arange(batch_size, device=cosine_sim_matrix.device)
        matched_similarities = cosine_sim_matrix[diagonal_indices, diagonal_indices]
        
        # Extract off-diagonal (non-matched pairs)
        # Create a mask to exclude diagonal elements
        mask = torch.eye(batch_size, device=cosine_sim_matrix.device, dtype=torch.bool)
        off_diagonal_mask = ~mask
        non_matched_similarities = cosine_sim_matrix[off_diagonal_mask]
        
        # Compute statistics
        stats = {
            'mean_matched_sim': matched_similarities.mean().item(),
            'mean_non_matched_sim': non_matched_similarities.mean().item(),
            'max_sim': cosine_sim_matrix.max().item(),
            'min_sim': cosine_sim_matrix.min().item(),
            'std_matched_sim': matched_similarities.std().item(),
            'std_non_matched_sim': non_matched_similarities.std().item(),
        }
        
        return stats
    
    def compute_pairwise_cosine_similarity(
        self,
        image_features: torch.Tensor,
        text_features: torch.Tensor,
        normalize: bool = True
    ) -> torch.Tensor:
        """
        Compute pairwise cosine similarity for each image-text pair.
        
        This method computes the cosine similarity for each corresponding
        image-text pair in the batch (diagonal elements of similarity matrix).
        
        Args:
            image_features: Image feature tensor of shape (batch_size, feature_dim)
            text_features: Text feature tensor of shape (batch_size, feature_dim)
            normalize: Whether to normalize features before computing similarity.
        
        Returns:
            Pairwise cosine similarity tensor of shape (batch_size,)
        """
        if normalize:
            image_features = F.normalize(image_features, dim=-1)
            text_features = F.normalize(text_features, dim=-1)
        
        # Compute element-wise dot product for corresponding pairs
        # Shape: (batch_size,)
        pairwise_sim = (image_features * text_features).sum(dim=-1)
        
        return pairwise_sim
    
    def compute_teacher_student_similarity(
        self,
        student_image_features: torch.Tensor,
        student_text_features: torch.Tensor,
        teacher_image_features: torch.Tensor,
        teacher_text_features: torch.Tensor,
        normalize: bool = True
    ) -> Dict[str, float]:
        """
        Compute cosine similarity between teacher and student features.
        
        This method is particularly useful for knowledge distillation evaluation,
        comparing how well student features align with teacher features.
        
        Args:
            student_image_features: Student image features (batch_size, feature_dim)
            student_text_features: Student text features (batch_size, feature_dim)
            teacher_image_features: Teacher image features (batch_size, feature_dim)
            teacher_text_features: Teacher text features (batch_size, feature_dim)
            normalize: Whether to normalize features before computing similarity.
        
        Returns:
            Dictionary containing teacher-student similarity metrics
        """
        # Compute student image-text similarity
        student_sim_stats = self.compute_batch_cosine_similarity(
            student_image_features, student_text_features, normalize=normalize
        )
        
        # Compute teacher image-text similarity
        teacher_sim_stats = self.compute_batch_cosine_similarity(
            teacher_image_features, teacher_text_features, normalize=normalize
        )
        
        # Compute student-teacher feature alignment
        # Handle dimension mismatch between student and teacher features
        if normalize:
            student_image_features = F.normalize(student_image_features, dim=-1)
            student_text_features = F.normalize(student_text_features, dim=-1)
            teacher_image_features = F.normalize(teacher_image_features, dim=-1)
            teacher_text_features = F.normalize(teacher_text_features, dim=-1)
        
        # Image feature alignment
        # Check if dimensions match
        if student_image_features.shape[-1] == teacher_image_features.shape[-1]:
            image_alignment = (student_image_features * teacher_image_features).sum(dim=-1).mean().item()
        else:
            # For different dimensions, compute pairwise cosine similarity
            # This computes similarity between each student feature and corresponding teacher feature
            # by projecting to the minimum dimension or using a different approach
            # For now, we'll compute the mean cosine similarity across the batch
            # by computing dot product after ensuring same dimension
            min_dim = min(student_image_features.shape[-1], teacher_image_features.shape[-1])
            student_img_proj = student_image_features[..., :min_dim]
            teacher_img_proj = teacher_image_features[..., :min_dim]
            image_alignment = (student_img_proj * teacher_img_proj).sum(dim=-1).mean().item()
        
        # Text feature alignment
        if student_text_features.shape[-1] == teacher_text_features.shape[-1]:
            text_alignment = (student_text_features * teacher_text_features).sum(dim=-1).mean().item()
        else:
            # For different dimensions, compute pairwise cosine similarity
            min_dim = min(student_text_features.shape[-1], teacher_text_features.shape[-1])
            student_txt_proj = student_text_features[..., :min_dim]
            teacher_txt_proj = teacher_text_features[..., :min_dim]
            text_alignment = (student_txt_proj * teacher_txt_proj).sum(dim=-1).mean().item()
        
        # Combine statistics
        stats = {
            'student_mean_matched_sim': student_sim_stats['mean_matched_sim'],
            'teacher_mean_matched_sim': teacher_sim_stats['mean_matched_sim'],
            'student_mean_non_matched_sim': student_sim_stats['mean_non_matched_sim'],
            'teacher_mean_non_matched_sim': teacher_sim_stats['mean_non_matched_sim'],
            'image_feature_alignment': image_alignment,
            'text_feature_alignment': text_alignment,
            'sim_gap_matched': teacher_sim_stats['mean_matched_sim'] - student_sim_stats['mean_matched_sim'],
            'sim_gap_non_matched': teacher_sim_stats['mean_non_matched_sim'] - student_sim_stats['mean_non_matched_sim'],
        }
        
        return stats


def compute_cosine_similarity_simple(
    image_features: torch.Tensor,
    text_features: torch.Tensor,
    normalize: bool = True
) -> torch.Tensor:
    """
    Simple utility function to compute cosine similarity matrix.
    
    This is a convenience function for quick cosine similarity computation
    without instantiating the CosineSimilarityCalculator class.
    
    Args:
        image_features: Image feature tensor of shape (batch_size, feature_dim)
        text_features: Text feature tensor of shape (batch_size, feature_dim)
        normalize: Whether to normalize features before computing similarity.
    
    Returns:
        Cosine similarity matrix of shape (batch_size, batch_size)
    """
    if normalize:
        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
    
    return image_features @ text_features.t()



