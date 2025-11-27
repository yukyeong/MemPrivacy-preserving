"""
Membership Inference Attack Evaluation Metrics

This module provides comprehensive evaluation metrics for CLIP Membership Inference Attacks,
including ACC, TPR@FPR, AUC, Precision, and F1-Score calculations.
"""

import numpy as np
from typing import Tuple, Dict, Optional
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    roc_curve,
    precision_score,
    f1_score,
    confusion_matrix
)


def compute_tpr_at_fpr(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    fpr_threshold: float
) -> float:
    """
    Compute True Positive Rate (TPR) at a specific False Positive Rate (FPR) threshold.
    
    Args:
        y_true: Ground truth binary labels (0 or 1)
        y_scores: Prediction scores or probabilities
        fpr_threshold: Target FPR threshold (e.g., 0.01 for 1%, 0.05 for 5%, 0.10 for 10%)
        
    Returns:
        TPR value at the specified FPR threshold
    """
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    
    # Find the index where FPR is closest to the threshold
    fpr_indices = np.where(fpr <= fpr_threshold)[0]
    
    if len(fpr_indices) == 0:
        # If no FPR value is below threshold, return TPR at minimum FPR
        return tpr[0] if len(tpr) > 0 else 0.0
    
    # Return TPR at the highest FPR that is still <= threshold
    idx = fpr_indices[-1]
    return tpr[idx]


def evaluate_mia_metrics(
    y_true: np.ndarray,
    y_scores: np.ndarray,
    y_pred: Optional[np.ndarray] = None
) -> Dict[str, float]:
    """
    Compute comprehensive MIA evaluation metrics.
    
    This function calculates:
    - ACC (MIAacc Accuracy): Attack accuracy, proportion of correct member/non-member predictions
    - TPR@1%FPR: True Positive Rate at 1% False Positive Rate
    - TPR@5%FPR: True Positive Rate at 5% False Positive Rate
    - TPR@10%FPR: True Positive Rate at 10% False Positive Rate
    - AUC: Area Under Curve, overall attack performance across all thresholds
    - Precision: Proportion of predicted members that are actually members
    - F1-Score: Harmonic mean of precision and recall
    
    Args:
        y_true: Ground truth binary labels (0 for non-member, 1 for member)
        y_scores: Prediction scores or probabilities (higher = more likely to be member)
        y_pred: Optional binary predictions (0 or 1). If None, will be computed from y_scores using 0.5 threshold
        
    Returns:
        Dictionary containing all evaluation metrics
    """
    # Convert scores to binary predictions if not provided
    if y_pred is None:
        y_pred = (y_scores >= 0.5).astype(int)
    
    # Ensure inputs are numpy arrays
    y_true = np.asarray(y_true)
    y_scores = np.asarray(y_scores)
    y_pred = np.asarray(y_pred)
    
    # Compute ACC (MIAacc Accuracy)
    acc = accuracy_score(y_true, y_pred)
    
    # Compute AUC
    try:
        auc_score = roc_auc_score(y_true, y_scores)
    except ValueError:
        # Handle case where all labels are the same
        auc_score = 0.0
    
    # Compute TPR@FPR metrics
    tpr_at_1_fpr = compute_tpr_at_fpr(y_true, y_scores, 0.01)
    tpr_at_5_fpr = compute_tpr_at_fpr(y_true, y_scores, 0.05)
    tpr_at_10_fpr = compute_tpr_at_fpr(y_true, y_scores, 0.10)
    
    # Compute Precision
    try:
        precision = precision_score(y_true, y_pred, zero_division=0)
    except ValueError:
        precision = 0.0
    
    # Compute F1-Score
    try:
        f1 = f1_score(y_true, y_pred, zero_division=0)
    except ValueError:
        f1 = 0.0
    
    # Compute confusion matrix for additional insights
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    
    # Compute Recall (TPR)
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    
    metrics = {
        'ACC': acc,
        'MIAacc': acc,  # Alias for ACC
        'AUC': auc_score,
        'TPR@1%FPR': tpr_at_1_fpr,
        'TPR@5%FPR': tpr_at_5_fpr,
        'TPR@10%FPR': tpr_at_10_fpr,
        'Precision': precision,
        'F1-Score': f1,
        'Recall': recall,
        'TP': int(tp),
        'TN': int(tn),
        'FP': int(fp),
        'FN': int(fn)
    }
    
    return metrics


def print_mia_metrics(metrics: Dict[str, float], prefix: str = "") -> None:
    """
    Print MIA evaluation metrics in a formatted way.
    
    Args:
        metrics: Dictionary of metrics from evaluate_mia_metrics
        prefix: Optional prefix string for the output (e.g., "[WSA]", "[CSA]")
    """
    print(f"{prefix} MIA Evaluation Metrics:")
    print(f"{prefix}   ACC (MIAacc Accuracy): {metrics['ACC']:.4f}")
    print(f"{prefix}   AUC (Area Under Curve): {metrics['AUC']:.4f}")
    print(f"{prefix}   TPR@1%FPR: {metrics['TPR@1%FPR']:.4f}")
    print(f"{prefix}   TPR@5%FPR: {metrics['TPR@5%FPR']:.4f}")
    print(f"{prefix}   TPR@10%FPR: {metrics['TPR@10%FPR']:.4f}")
    print(f"{prefix}   Precision: {metrics['Precision']:.4f}")
    print(f"{prefix}   F1-Score: {metrics['F1-Score']:.4f}")
    print(f"{prefix}   Recall: {metrics['Recall']:.4f}")
    print(f"{prefix}   Confusion Matrix: TP={metrics['TP']}, TN={metrics['TN']}, FP={metrics['FP']}, FN={metrics['FN']}")


def print_mia_metrics_mean_std(metrics_mean_std: Dict[str, str], prefix: str = "") -> None:
    """
    Print MIA evaluation metrics in mean ± std format.
    
    Args:
        metrics_mean_std: Dictionary of metrics in "mean ± std" string format
        prefix: Optional prefix string for the output (e.g., "[WSA]", "[CSA]")
    """
    print(f"{prefix} MIA Evaluation Metrics (Mean ± Std):")
    print(f"{prefix}   ACC (MIAacc Accuracy): {metrics_mean_std.get('ACC', 'N/A')}")
    print(f"{prefix}   AUC (Area Under Curve): {metrics_mean_std.get('AUC', 'N/A')}")
    print(f"{prefix}   TPR@1%FPR: {metrics_mean_std.get('TPR@1%FPR', 'N/A')}")
    print(f"{prefix}   TPR@5%FPR: {metrics_mean_std.get('TPR@5%FPR', 'N/A')}")
    print(f"{prefix}   TPR@10%FPR: {metrics_mean_std.get('TPR@10%FPR', 'N/A')}")


def evaluate_mia_from_predictions(
    predictions: np.ndarray,
    ground_truth: np.ndarray,
    use_sigmoid: bool = True
) -> Dict[str, float]:
    """
    Evaluate MIA metrics from model predictions (logits) and ground truth labels.
    
    Args:
        predictions: Model predictions (logits or probabilities)
        ground_truth: Ground truth binary labels
        use_sigmoid: If True, apply sigmoid to convert logits to probabilities
        
    Returns:
        Dictionary containing all evaluation metrics
    """
    # Convert predictions to scores
    if use_sigmoid:
        try:
            import torch
            import torch.nn.functional as F
            if isinstance(predictions, np.ndarray):
                predictions_tensor = torch.from_numpy(predictions)
            else:
                predictions_tensor = predictions
            
            if predictions_tensor.ndim > 1:
                # If predictions are logits for binary classification, extract positive class
                if predictions_tensor.shape[1] == 2:
                    y_scores = F.softmax(predictions_tensor, dim=1)[:, 1].numpy()
                else:
                    y_scores = F.sigmoid(predictions_tensor).numpy()
            else:
                y_scores = F.sigmoid(predictions_tensor).numpy()
        except ImportError:
            # Fallback to numpy if torch is not available
            y_scores = np.asarray(predictions)
            if y_scores.ndim > 1:
                from scipy.special import softmax, expit
                if y_scores.shape[1] == 2:
                    y_scores = softmax(y_scores, axis=1)[:, 1]
                else:
                    y_scores = expit(y_scores.flatten())
            else:
                from scipy.special import expit
                y_scores = expit(y_scores)
    else:
        y_scores = np.asarray(predictions)
        if y_scores.ndim > 1:
            # If 2D array, assume binary classification and extract positive class
            if y_scores.shape[1] == 2:
                from scipy.special import softmax
                y_scores = softmax(y_scores, axis=1)[:, 1]
            else:
                y_scores = y_scores.flatten()
    
    return evaluate_mia_metrics(ground_truth, y_scores)

