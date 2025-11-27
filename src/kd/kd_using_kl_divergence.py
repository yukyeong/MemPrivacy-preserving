"""
KL Divergence-based Knowledge Distillation for MemPrivacy-preserving

This module implements knowledge distillation using Kullback-Leibler (KL) divergence
for defending against membership inference attacks in CLIP models. It focuses on
aligning the distribution of student model's image encoder with teacher model's 
text encoder outputs for cross-modal knowledge transfer.

Based on the ICL (Image-Text Cross-modal Learning) method and classical knowledge
distillation techniques using KL divergence loss.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union, Any
import logging
import numpy as np

logger = logging.getLogger(__name__)


class DistillKL(nn.Module):
    """
    KL Divergence loss for knowledge distillation.
    
    This class implements the KL divergence loss used in knowledge distillation,
    with temperature scaling for softmax distributions.
    """
    
    def __init__(self, T: float = 4.0) -> None:
        """
        Initialize the KL divergence loss.
        
        Args:
            T: Temperature parameter for softmax scaling
        """
        super(DistillKL, self).__init__()
        self.T = T
        
    def forward(
        self, 
        student_logits: torch.Tensor, 
        teacher_logits: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute KL divergence loss between student and teacher distributions.
        
        Args:
            student_logits: Student model logits
            teacher_logits: Teacher model logits
            
        Returns:
            KL divergence loss
        """
        student_log_soft = F.log_softmax(student_logits / self.T, dim=1)
        teacher_soft = F.softmax(teacher_logits / self.T, dim=1)
        
        return F.kl_div(student_log_soft, teacher_soft, reduction='batchmean') * (self.T ** 2)


class KLDivergenceKD(nn.Module):
    """
    KL Divergence-based Knowledge Distillation for Cross-modal Learning.
    
    This class implements knowledge distillation using KL divergence to align
    student model's image encoder distribution with teacher model's text encoder
    distribution. This is particularly useful for defending against membership
    inference attacks while preserving model performance.
    """
    
    def __init__(
        self,
        teacher_model: nn.Module,
        student_model: nn.Module,
        temperature: float = 4.0,
        alpha_icl: float = 1.0,
        alpha_kl: float = 0.5,
        alpha_task: float = 0.5,
        device: str = 'cuda',
        embed_dim_align: bool = True
    ) -> None:
        """
        Initialize the KL Divergence Knowledge Distillation module.
        
        Args:
            teacher_model: Pre-trained teacher model (CLIP)
            student_model: Student model to be trained
            temperature: Temperature for softmax in distillation
            alpha_icl: Weight for ICL (Image-Text Cross-modal) loss
            alpha_kl: Weight for KL divergence loss
            alpha_task: Weight for task-specific loss
            device: Device to run the models on
            embed_dim_align: Whether to align embedding dimensions
        """
        super(KLDivergenceKD, self).__init__()
        
        self.teacher_model = teacher_model
        self.student_model = student_model
        self.temperature = temperature
        self.alpha_icl = alpha_icl
        self.alpha_kl = alpha_kl
        self.alpha_task = alpha_task
        self.device = device
        
        # Freeze teacher model
        for param in self.teacher_model.parameters():
            param.requires_grad = False
        self.teacher_model.eval()
        
        # KL divergence loss
        self.kl_loss = DistillKL(T=temperature)
        
        # Cross-modal logit scale parameters
        self.cross_logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        
        # Embedding dimension alignment (if needed)
        self.embed_dim_align = embed_dim_align
        if embed_dim_align:
            # Get embedding dimensions
            teacher_embed_dim = self._get_embed_dim(teacher_model)
            student_embed_dim = self._get_embed_dim(student_model)
            
            if teacher_embed_dim != student_embed_dim:
                self.visual_proj = nn.Linear(student_embed_dim, teacher_embed_dim)
                self.text_proj = nn.Linear(student_embed_dim, teacher_embed_dim)
                logger.info(f"Added projection layers: {student_embed_dim} -> {teacher_embed_dim}")
            else:
                self.visual_proj = None
                self.text_proj = None
        
        logger.info(f"Initialized KL Divergence KD with temperature={temperature}, "
                   f"alpha_icl={alpha_icl}, alpha_kl={alpha_kl}, alpha_task={alpha_task}")
    
    def _get_embed_dim(self, model: nn.Module) -> int:
        """
        Get the embedding dimension of a model.
        
        Args:
            model: The model to get embedding dimension from
            
        Returns:
            Embedding dimension
        """
        # Try to get from visual encoder
        if hasattr(model, 'visual') and hasattr(model.visual, 'output_dim'):
            return model.visual.output_dim
        elif hasattr(model, 'visual') and hasattr(model.visual, 'embed_dim'):
            return model.visual.embed_dim
        # Try to get from text encoder
        elif hasattr(model, 'transformer') and hasattr(model.transformer, 'embed_dim'):
            return model.transformer.embed_dim
        # Default fallback
        else:
            return 512
    
    def forward(
        self, 
        images: torch.Tensor, 
        texts: torch.Tensor,
        return_metrics: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for KL divergence knowledge distillation.
        
        Args:
            images: Input images tensor [batch_size, channels, height, width]
            texts: Input text tokens tensor [batch_size, seq_len]
            return_metrics: Whether to return additional metrics
            
        Returns:
            Dictionary containing losses and outputs
        """
        batch_size = images.size(0)
        device = images.device
        
        # Get teacher outputs (no gradients)
        with torch.no_grad():
            teacher_outputs = self._get_teacher_outputs(images, texts)
        
        # Get student outputs
        student_outputs = self._get_student_outputs(images, texts)
        
        # Compute ICL loss (Image-Text Cross-modal Learning)
        icl_loss = self._compute_icl_loss(
            student_outputs, teacher_outputs, batch_size, device
        )
        
        # Compute KL divergence loss for distribution alignment
        kl_loss = self._compute_kl_divergence_loss(
            student_outputs, teacher_outputs
        )
        
        # Compute task-specific loss (contrastive learning)
        task_loss = self._compute_task_loss(student_outputs, batch_size, device)
        
        # Total loss
        total_loss = (
            self.alpha_icl * icl_loss + 
            self.alpha_kl * kl_loss + 
            self.alpha_task * task_loss
        )
        
        result = {
            'total_loss': total_loss,
            'icl_loss': icl_loss,
            'kl_loss': kl_loss,
            'task_loss': task_loss,
            'student_outputs': student_outputs,
            'teacher_outputs': teacher_outputs
        }
        
        if return_metrics:
            result.update(self._compute_privacy_metrics(student_outputs, teacher_outputs))
        
        return result
    
    def _get_teacher_outputs(
        self, 
        images: torch.Tensor, 
        texts: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Get teacher model outputs.
        
        Args:
            images: Input images tensor
            texts: Input text tokens tensor
            
        Returns:
            Dictionary containing teacher model outputs
        """
        teacher_image_features = self.teacher_model.encode_image(images)
        teacher_text_features = self.teacher_model.encode_text(texts)
        
        # Normalize features
        teacher_image_features = F.normalize(teacher_image_features, dim=-1)
        teacher_text_features = F.normalize(teacher_text_features, dim=-1)
        
        return {
            'image_features': teacher_image_features,
            'text_features': teacher_text_features
        }
    
    def _get_student_outputs(
        self, 
        images: torch.Tensor, 
        texts: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Get student model outputs.
        
        Args:
            images: Input images tensor
            texts: Input text tokens tensor
            
        Returns:
            Dictionary containing student model outputs
        """
        student_image_features = self.student_model.encode_image(images)
        student_text_features = self.student_model.encode_text(texts)
        
        # Apply projection if needed
        if self.visual_proj is not None:
            student_image_features = self.visual_proj(student_image_features)
        if self.text_proj is not None:
            student_text_features = self.text_proj(student_text_features)
        
        # Normalize features
        student_image_features = F.normalize(student_image_features, dim=-1)
        student_text_features = F.normalize(student_text_features, dim=-1)
        
        return {
            'image_features': student_image_features,
            'text_features': student_text_features
        }
    
    def _compute_icl_loss(
        self,
        student_outputs: Dict[str, torch.Tensor],
        teacher_outputs: Dict[str, torch.Tensor],
        batch_size: int,
        device: torch.device
    ) -> torch.Tensor:
        """
        Compute ICL (Image-Text Cross-modal Learning) loss.
        
        This loss aligns student's image features with teacher's text features
        and student's text features with teacher's image features.
        
        Args:
            student_outputs: Student model outputs
            teacher_outputs: Teacher model outputs
            batch_size: Batch size
            device: Device tensor
            
        Returns:
            ICL loss
        """
        # Cross-modal similarities
        logits_per_s_image_to_t_text = self.cross_logit_scale * torch.matmul(
            student_outputs['image_features'], 
            teacher_outputs['text_features'].T
        )
        logits_per_s_text_to_t_image = self.cross_logit_scale * torch.matmul(
            student_outputs['text_features'], 
            teacher_outputs['image_features'].T
        )
        
        # Create labels for contrastive learning
        labels = torch.arange(batch_size, device=device)
        
        # Cross-modal losses
        icl_loss = (
            F.cross_entropy(logits_per_s_image_to_t_text, labels) +
            F.cross_entropy(logits_per_s_text_to_t_image, labels)
        ) / 2
        
        return icl_loss
    
    def _compute_kl_divergence_loss(
        self,
        student_outputs: Dict[str, torch.Tensor],
        teacher_outputs: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """
        Compute KL divergence loss for distribution alignment.
        
        This loss aligns the distribution of student's image encoder with
        teacher's text encoder outputs using KL divergence.
        
        Args:
            student_outputs: Student model outputs
            teacher_outputs: Teacher model outputs
            
        Returns:
            KL divergence loss
        """
        # Compute similarity matrices
        student_sim = torch.matmul(
            student_outputs['image_features'], 
            student_outputs['text_features'].T
        )
        teacher_sim = torch.matmul(
            teacher_outputs['image_features'], 
            teacher_outputs['text_features'].T
        )
        
        # KL divergence loss for similarity distributions
        kl_loss = self.kl_loss(student_sim, teacher_sim)
        
        # Additional feature-level KL divergence
        student_image_log_soft = F.log_softmax(
            student_outputs['image_features'] / self.temperature, dim=-1
        )
        teacher_text_soft = F.softmax(
            teacher_outputs['text_features'] / self.temperature, dim=-1
        )
        
        feature_kl_loss = F.kl_div(
            student_image_log_soft, teacher_text_soft, reduction='batchmean'
        ) * (self.temperature ** 2)
        
        return kl_loss + 0.1 * feature_kl_loss
    
    def _compute_task_loss(
        self, 
        student_outputs: Dict[str, torch.Tensor],
        batch_size: int,
        device: torch.device
    ) -> torch.Tensor:
        """
        Compute task-specific loss (contrastive learning).
        
        Args:
            student_outputs: Student model outputs
            batch_size: Batch size
            device: Device tensor
            
        Returns:
            Task loss
        """
        # Compute similarity matrix
        similarity = torch.matmul(
            student_outputs['image_features'], 
            student_outputs['text_features'].T
        )
        
        # Create labels for contrastive learning
        labels = torch.arange(batch_size, device=device)
        
        # Compute cross-entropy loss
        loss_i2t = F.cross_entropy(similarity, labels)
        loss_t2i = F.cross_entropy(similarity.T, labels)
        
        return (loss_i2t + loss_t2i) / 2
    
    def _compute_privacy_metrics(
        self,
        student_outputs: Dict[str, torch.Tensor],
        teacher_outputs: Dict[str, torch.Tensor]
    ) -> Dict[str, float]:
        """
        Compute privacy-related metrics for the student model.
        
        Args:
            student_outputs: Student model outputs
            teacher_outputs: Teacher model outputs
            
        Returns:
            Dictionary containing privacy metrics
        """
        # Compute feature similarity between student and teacher
        student_image_norm = F.normalize(student_outputs['image_features'], dim=-1)
        teacher_text_norm = F.normalize(teacher_outputs['text_features'], dim=-1)
        
        # Cosine similarity
        cosine_sim = torch.mean(
            torch.sum(student_image_norm * teacher_text_norm, dim=-1)
        ).item()
        
        # Feature distance
        feature_distance = torch.mean(
            F.mse_loss(student_outputs['image_features'], teacher_outputs['text_features'])
        ).item()
        
        # Privacy score (higher is better for privacy)
        privacy_score = 1.0 - cosine_sim
        
        return {
            'privacy_score': privacy_score,
            'cosine_similarity': cosine_sim,
            'feature_distance': feature_distance,
            'defense_effectiveness': min(privacy_score * 2, 1.0)  # Normalized defense score
        }
    
    def get_model_parameters(self) -> Dict[str, int]:
        """
        Get the number of parameters in teacher and student models.
        
        Returns:
            Dictionary containing parameter counts
        """
        teacher_params = sum(p.numel() for p in self.teacher_model.parameters())
        student_params = sum(p.numel() for p in self.student_model.parameters())
        
        return {
            'teacher_parameters': teacher_params,
            'student_parameters': student_params,
            'compression_ratio': teacher_params / student_params if student_params > 0 else 0
        }
    
    def save_checkpoint(self, path: str, epoch: int, optimizer_state: Optional[Dict] = None) -> None:
        """
        Save model checkpoint.
        
        Args:
            path: Path to save checkpoint
            epoch: Current epoch
            optimizer_state: Optimizer state dict
        """
        checkpoint = {
            'epoch': epoch,
            'student_model_state_dict': self.student_model.state_dict(),
            'cross_logit_scale': self.cross_logit_scale,
            'temperature': self.temperature,
            'alpha_icl': self.alpha_icl,
            'alpha_kl': self.alpha_kl,
            'alpha_task': self.alpha_task
        }
        
        if optimizer_state is not None:
            checkpoint['optimizer_state_dict'] = optimizer_state
        
        if self.visual_proj is not None:
            checkpoint['visual_proj_state_dict'] = self.visual_proj.state_dict()
        if self.text_proj is not None:
            checkpoint['text_proj_state_dict'] = self.text_proj.state_dict()
        
        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str) -> int:
        """
        Load model checkpoint.
        
        Args:
            path: Path to checkpoint
            
        Returns:
            Epoch number
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        self.student_model.load_state_dict(checkpoint['student_model_state_dict'])
        self.cross_logit_scale.data = checkpoint['cross_logit_scale']
        
        if self.visual_proj is not None and 'visual_proj_state_dict' in checkpoint:
            self.visual_proj.load_state_dict(checkpoint['visual_proj_state_dict'])
        if self.text_proj is not None and 'text_proj_state_dict' in checkpoint:
            self.text_proj.load_state_dict(checkpoint['text_proj_state_dict'])
        
        epoch = checkpoint.get('epoch', 0)
        logger.info(f"Checkpoint loaded from {path}, epoch: {epoch}")
        
        return epoch


class PrivacyAwareKLDivergenceKD(KLDivergenceKD):
    """
    Privacy-aware extension of KL Divergence Knowledge Distillation.
    
    This class adds additional privacy-preserving mechanisms to the standard
    KL divergence knowledge distillation approach.
    """
    
    def __init__(
        self,
        teacher_model: nn.Module,
        student_model: nn.Module,
        temperature: float = 4.0,
        alpha_icl: float = 1.0,
        alpha_kl: float = 0.5,
        alpha_task: float = 0.5,
        alpha_privacy: float = 0.1,
        device: str = 'cuda',
        embed_dim_align: bool = True,
        noise_scale: float = 0.01
    ) -> None:
        """
        Initialize the Privacy-aware KL Divergence Knowledge Distillation module.
        
        Args:
            teacher_model: Pre-trained teacher model (CLIP)
            student_model: Student model to be trained
            temperature: Temperature for softmax in distillation
            alpha_icl: Weight for ICL loss
            alpha_kl: Weight for KL divergence loss
            alpha_task: Weight for task-specific loss
            alpha_privacy: Weight for privacy loss
            device: Device to run the models on
            embed_dim_align: Whether to align embedding dimensions
            noise_scale: Scale of noise for privacy enhancement
        """
        super().__init__(
            teacher_model, student_model, temperature, alpha_icl, 
            alpha_kl, alpha_task, device, embed_dim_align
        )
        
        self.alpha_privacy = alpha_privacy
        self.noise_scale = noise_scale
        
        logger.info(f"Initialized Privacy-aware KL Divergence KD with "
                   f"alpha_privacy={alpha_privacy}, noise_scale={noise_scale}")
    
    def _add_privacy_noise(self, features: torch.Tensor) -> torch.Tensor:
        """
        Add noise to features for privacy enhancement.
        
        Args:
            features: Input features
            
        Returns:
            Features with added noise
        """
        noise = torch.randn_like(features) * self.noise_scale
        return features + noise
    
    def forward(
        self, 
        images: torch.Tensor, 
        texts: torch.Tensor,
        return_metrics: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with privacy-aware mechanisms.
        
        Args:
            images: Input images tensor
            texts: Input text tokens tensor
            return_metrics: Whether to return additional metrics
            
        Returns:
            Dictionary containing losses and outputs
        """
        # Get base results
        result = super().forward(images, texts, return_metrics)
        
        # Add privacy loss
        privacy_loss = self._compute_privacy_loss(
            result['student_outputs'], result['teacher_outputs']
        )
        
        # Update total loss
        result['privacy_loss'] = privacy_loss
        result['total_loss'] = result['total_loss'] + self.alpha_privacy * privacy_loss
        
        return result
    
    def _compute_privacy_loss(
        self,
        student_outputs: Dict[str, torch.Tensor],
        teacher_outputs: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """
        Compute privacy-preserving loss.
        
        Args:
            student_outputs: Student model outputs
            teacher_outputs: Teacher model outputs
            
        Returns:
            Privacy loss
        """
        # Encourage diversity in student features
        student_image_features = student_outputs['image_features']
        student_text_features = student_outputs['text_features']
        
        # Diversity loss: encourage features to be different from each other
        image_diversity = torch.mean(
            torch.sum(student_image_features * student_image_features, dim=-1)
        )
        text_diversity = torch.mean(
            torch.sum(student_text_features * student_text_features, dim=-1)
        )
        
        # Regularization loss
        privacy_loss = -(image_diversity + text_diversity) / 2
        
        return privacy_loss

