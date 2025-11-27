"""
Defense Module for MemPrivacy-preserving

This module implements defense strategies against membership inference attacks
using knowledge distillation and other privacy-preserving techniques.
"""

from .kd_defense import KDDefense
from .privacy_metrics import PrivacyMetrics

__all__ = [
    'KDDefense',
    'PrivacyMetrics'
]















