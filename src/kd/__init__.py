"""
Knowledge Distillation Module for MemPrivacy-preserving

This module implements knowledge distillation techniques for defending against
membership inference attacks in multimodal contrastive learning.
"""

from .distillation import KnowledgeDistillation
from .teacher_fusion import TeacherFusion
from .masknet import MaskNet
from .kd_using_kl_divergence import (
    KLDivergenceKD, 
    PrivacyAwareKLDivergenceKD, 
    DistillKL
)

__all__ = [
    'KnowledgeDistillation',
    'TeacherFusion', 
    'MaskNet',
    'KLDivergenceKD',
    'PrivacyAwareKLDivergenceKD',
    'DistillKL'
]






