"""
Membership Inference Attack Module for MemPrivacy-preserving

This module implements membership inference attacks (MIA) for evaluating
privacy vulnerabilities in CLIP models and knowledge distillation defenses.
"""

from .attack import MembershipInferenceAttack
from .evaluation import MIAEvaluator
from .utils import MIAAttackUtils

__all__ = [
    'MembershipInferenceAttack',
    'MIAEvaluator',
    'MIAAttackUtils'
]















