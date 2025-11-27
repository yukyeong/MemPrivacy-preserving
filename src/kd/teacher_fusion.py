"""
Teacher Model Fusion Module

This module implements multi-teacher fusion strategies for knowledge distillation
in multimodal contrastive learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union
import logging

logger = logging.getLogger(__name__)


class TeacherFusion(nn.Module):
    """
    Multi-teacher fusion module for knowledge distillation.
    
    This class implements various strategies to fuse knowledge from multiple
    teacher models (multi-modal/single-modal) for better distillation.
    """
    
    def __init__(
        self,
        teacher_models: List[nn.Module],
        fusion_strategy: str = 'weighted_average',
        learnable_weights: bool = True,
        device: str = 'cuda'
    ) -> None:
        """
        Initialize the Teacher Fusion module.
        
        Args:
            teacher_models: List of pre-trained teacher models
            fusion_strategy: Strategy for fusing teacher outputs ('weighted_average', 'attention', 'ensemble')
            learnable_weights: Whether to use learnable fusion weights
            device: Device to run the models on
        """
        super(TeacherFusion, self).__init__()
        
        self.teacher_models = nn.ModuleList(teacher_models)
        self.fusion_strategy = fusion_strategy
        self.learnable_weights = learnable_weights
        self.device = device
        self.num_teachers = len(teacher_models)
        
        # Freeze all teacher models
        for teacher in self.teacher_models:
            for param in teacher.parameters():
                param.requires_grad = False
            teacher.eval()
        
        # Initialize fusion weights
        if self.learnable_weights:
            if fusion_strategy == 'weighted_average':
                self.fusion_weights = nn.Parameter(torch.ones(self.num_teachers) / self.num_teachers)
            elif fusion_strategy == 'attention':
                self.attention_net = nn.Sequential(
                    nn.Linear(self.num_teachers, self.num_teachers * 2),
                    nn.ReLU(),
                    nn.Linear(self.num_teachers * 2, self.num_teachers),
                    nn.Softmax(dim=-1)
                )
        
        logger.info(f"Initialized Teacher Fusion with {self.num_teachers} teachers, strategy: {fusion_strategy}")
    
    def forward(
        self, 
        images: torch.Tensor, 
        texts: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for multi-teacher fusion.
        
        Args:
            images: Input images tensor
            texts: Input text tokens tensor
            
        Returns:
            Dictionary containing fused teacher outputs
        """
        teacher_outputs = []
        
        # Get outputs from all teachers
        with torch.no_grad():
            for teacher in self.teacher_models:
                outputs = self._get_teacher_outputs(teacher, images, texts)
                teacher_outputs.append(outputs)
        
        # Fuse teacher outputs
        fused_outputs = self._fuse_outputs(teacher_outputs)
        
        return fused_outputs
    
    def _get_teacher_outputs(
        self, 
        teacher: nn.Module, 
        images: torch.Tensor, 
        texts: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Get outputs from a single teacher model.
        
        Args:
            teacher: Teacher model
            images: Input images tensor
            texts: Input text tokens tensor
            
        Returns:
            Dictionary containing teacher model outputs
        """
        image_features = teacher.encode_image(images)
        text_features = teacher.encode_text(texts)
        
        # Normalize features
        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)
        
        # Compute similarity matrix
        similarity = torch.matmul(image_features, text_features.T)
        
        return {
            'image_features': image_features,
            'text_features': text_features,
            'similarity': similarity
        }
    
    def _fuse_outputs(
        self, 
        teacher_outputs: List[Dict[str, torch.Tensor]]
    ) -> Dict[str, torch.Tensor]:
        """
        Fuse outputs from multiple teachers.
        
        Args:
            teacher_outputs: List of outputs from each teacher
            
        Returns:
            Dictionary containing fused outputs
        """
        if self.fusion_strategy == 'weighted_average':
            return self._weighted_average_fusion(teacher_outputs)
        elif self.fusion_strategy == 'attention':
            return self._attention_fusion(teacher_outputs)
        elif self.fusion_strategy == 'ensemble':
            return self._ensemble_fusion(teacher_outputs)
        else:
            raise ValueError(f"Unknown fusion strategy: {self.fusion_strategy}")
    
    def _weighted_average_fusion(
        self, 
        teacher_outputs: List[Dict[str, torch.Tensor]]
    ) -> Dict[str, torch.Tensor]:
        """
        Fuse outputs using weighted average.
        
        Args:
            teacher_outputs: List of outputs from each teacher
            
        Returns:
            Dictionary containing fused outputs
        """
        weights = F.softmax(self.fusion_weights, dim=0)
        
        fused_image_features = torch.zeros_like(teacher_outputs[0]['image_features'])
        fused_text_features = torch.zeros_like(teacher_outputs[0]['text_features'])
        fused_similarity = torch.zeros_like(teacher_outputs[0]['similarity'])
        
        for i, outputs in enumerate(teacher_outputs):
            weight = weights[i]
            fused_image_features += weight * outputs['image_features']
            fused_text_features += weight * outputs['text_features']
            fused_similarity += weight * outputs['similarity']
        
        return {
            'image_features': fused_image_features,
            'text_features': fused_text_features,
            'similarity': fused_similarity
        }
    
    def _attention_fusion(
        self, 
        teacher_outputs: List[Dict[str, torch.Tensor]]
    ) -> Dict[str, torch.Tensor]:
        """
        Fuse outputs using attention mechanism.
        
        Args:
            teacher_outputs: List of outputs from each teacher
            
        Returns:
            Dictionary containing fused outputs
        """
        # Compute attention weights based on similarity scores
        similarity_scores = torch.stack([outputs['similarity'].mean() for outputs in teacher_outputs])
        attention_weights = self.attention_net(similarity_scores.unsqueeze(0)).squeeze(0)
        
        fused_image_features = torch.zeros_like(teacher_outputs[0]['image_features'])
        fused_text_features = torch.zeros_like(teacher_outputs[0]['text_features'])
        fused_similarity = torch.zeros_like(teacher_outputs[0]['similarity'])
        
        for i, outputs in enumerate(teacher_outputs):
            weight = attention_weights[i]
            fused_image_features += weight * outputs['image_features']
            fused_text_features += weight * outputs['text_features']
            fused_similarity += weight * outputs['similarity']
        
        return {
            'image_features': fused_image_features,
            'text_features': fused_text_features,
            'similarity': fused_similarity
        }
    
    def _ensemble_fusion(
        self, 
        teacher_outputs: List[Dict[str, torch.Tensor]]
    ) -> Dict[str, torch.Tensor]:
        """
        Fuse outputs using ensemble voting.
        
        Args:
            teacher_outputs: List of outputs from each teacher
            
        Returns:
            Dictionary containing fused outputs
        """
        # Simple average ensemble
        fused_image_features = torch.stack([outputs['image_features'] for outputs in teacher_outputs]).mean(dim=0)
        fused_text_features = torch.stack([outputs['text_features'] for outputs in teacher_outputs]).mean(dim=0)
        fused_similarity = torch.stack([outputs['similarity'] for outputs in teacher_outputs]).mean(dim=0)
        
        return {
            'image_features': fused_image_features,
            'text_features': fused_text_features,
            'similarity': fused_similarity
        }
    
    def get_fusion_weights(self) -> torch.Tensor:
        """
        Get current fusion weights.
        
        Returns:
            Fusion weights tensor
        """
        if self.fusion_strategy == 'weighted_average':
            return F.softmax(self.fusion_weights, dim=0)
        else:
            return torch.ones(self.num_teachers) / self.num_teachers
















