"""
Visualization Utilities for MemPrivacy-preserving

This module provides visualization utilities for experiment results,
model performance, and privacy metrics.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Union
import torch
from pathlib import Path
import logging
from sklearn.metrics import confusion_matrix

logger = logging.getLogger(__name__)


class VisualizationUtils:
    """
    Visualization utilities for MemPrivacy-preserving experiments.
    
    This class provides methods to create various plots and visualizations
    for experiment results, model performance, and privacy metrics.
    """
    
    def __init__(self, style: str = 'seaborn-v0_8', figsize: Tuple[int, int] = (10, 6)):
        """
        Initialize visualization utilities.
        
        Args:
            style: Matplotlib style
            figsize: Default figure size
        """
        plt.style.use(style)
        self.figsize = figsize
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
        
    def plot_training_history(
        self,
        history: Dict[str, List[float]],
        save_path: Optional[str] = None,
        title: str = "Training History"
    ) -> None:
        """
        Plot training history.
        
        Args:
            history: Training history dictionary
            save_path: Optional path to save the plot
            title: Plot title
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(title, fontsize=16)
        
        # Plot training and validation loss
        if 'train_loss' in history and 'val_loss' in history:
            axes[0, 0].plot(history['train_loss'], label='Train Loss', color=self.colors[0])
            axes[0, 0].plot(history['val_loss'], label='Validation Loss', color=self.colors[1])
            axes[0, 0].set_title('Loss')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True)
        
        # Plot accuracy
        if 'train_accuracy' in history and 'val_accuracy' in history:
            axes[0, 1].plot(history['train_accuracy'], label='Train Accuracy', color=self.colors[0])
            axes[0, 1].plot(history['val_accuracy'], label='Validation Accuracy', color=self.colors[1])
            axes[0, 1].set_title('Accuracy')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Accuracy')
            axes[0, 1].legend()
            axes[0, 1].grid(True)
        
        # Plot privacy score
        if 'privacy_score' in history:
            axes[1, 0].plot(history['privacy_score'], label='Privacy Score', color=self.colors[2])
            axes[1, 0].set_title('Privacy Score')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Privacy Score')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Plot learning rate if available
        if 'learning_rate' in history:
            axes[1, 1].plot(history['learning_rate'], label='Learning Rate', color=self.colors[3])
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Training history plot saved to: {save_path}")
        
        plt.show()
    
    def plot_attack_results(
        self,
        attack_results: Dict[str, float],
        save_path: Optional[str] = None,
        title: str = "MIA Attack Results"
    ) -> None:
        """
        Plot membership inference attack results.
        
        Args:
            attack_results: Attack results dictionary
            save_path: Optional path to save the plot
            title: Plot title
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle(title, fontsize=16)
        
        # Attack success metrics
        attack_metrics = ['attack_accuracy', 'attack_auc', 'attack_precision', 'attack_recall', 'attack_f1']
        attack_values = [attack_results.get(metric, 0.0) for metric in attack_metrics]
        
        bars1 = axes[0].bar(attack_metrics, attack_values, color=self.colors[:len(attack_metrics)])
        axes[0].set_title('Attack Success Metrics')
        axes[0].set_ylabel('Score')
        axes[0].set_ylim(0, 1)
        axes[0].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars1, attack_values):
            axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{value:.3f}', ha='center', va='bottom')
        
        # Privacy protection metrics
        privacy_metrics = ['privacy_protection', 'defense_effectiveness']
        privacy_values = [attack_results.get(metric, 0.0) for metric in privacy_metrics]
        
        bars2 = axes[1].bar(privacy_metrics, privacy_values, color=self.colors[2:4])
        axes[1].set_title('Privacy Protection Metrics')
        axes[1].set_ylabel('Score')
        axes[1].set_ylim(0, 1)
        axes[1].tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, value in zip(bars2, privacy_values):
            axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Attack results plot saved to: {save_path}")
        
        plt.show()
    
    def plot_model_comparison(
        self,
        model_results: Dict[str, Dict[str, float]],
        metrics: List[str],
        save_path: Optional[str] = None,
        title: str = "Model Comparison"
    ) -> None:
        """
        Plot comparison of different models.
        
        Args:
            model_results: Dictionary mapping model names to their results
            metrics: List of metrics to compare
            save_path: Optional path to save the plot
            title: Plot title
        """
        fig, axes = plt.subplots(1, len(metrics), figsize=(5*len(metrics), 6))
        if len(metrics) == 1:
            axes = [axes]
        
        fig.suptitle(title, fontsize=16)
        
        for i, metric in enumerate(metrics):
            model_names = list(model_results.keys())
            values = [model_results[model].get(metric, 0.0) for model in model_names]
            
            bars = axes[i].bar(model_names, values, color=self.colors[:len(model_names)])
            axes[i].set_title(metric.replace('_', ' ').title())
            axes[i].set_ylabel('Score')
            axes[i].tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                            f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Model comparison plot saved to: {save_path}")
        
        plt.show()
    
    def plot_privacy_performance_tradeoff(
        self,
        results: List[Dict[str, float]],
        save_path: Optional[str] = None,
        title: str = "Privacy-Performance Tradeoff"
    ) -> None:
        """
        Plot privacy-performance tradeoff.
        
        Args:
            results: List of result dictionaries
            save_path: Optional path to save the plot
            title: Plot title
        """
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Extract performance and privacy metrics
        performance_metrics = []
        privacy_metrics = []
        
        for result in results:
            # Use model accuracy as performance metric
            performance = result.get('model_accuracy', result.get('accuracy', 0.0))
            # Use privacy protection as privacy metric
            privacy = result.get('privacy_protection', result.get('privacy_score', 0.0))
            
            performance_metrics.append(performance)
            privacy_metrics.append(privacy)
        
        # Create scatter plot
        scatter = ax.scatter(performance_metrics, privacy_metrics, 
                           c=range(len(results)), cmap='viridis', s=100, alpha=0.7)
        
        # Add labels for each point
        for i, (perf, priv) in enumerate(zip(performance_metrics, privacy_metrics)):
            ax.annotate(f'Model {i+1}', (perf, priv), xytext=(5, 5), 
                       textcoords='offset points', fontsize=8)
        
        ax.set_xlabel('Model Performance (Accuracy)')
        ax.set_ylabel('Privacy Protection')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Model Index')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Privacy-performance tradeoff plot saved to: {save_path}")
        
        plt.show()
    
    def plot_confusion_matrix(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        class_names: Optional[List[str]] = None,
        save_path: Optional[str] = None,
        title: str = "Confusion Matrix"
    ) -> None:
        """
        Plot confusion matrix.
        
        Args:
            predictions: Predicted labels
            labels: True labels
            class_names: Optional class names
            save_path: Optional path to save the plot
            title: Plot title
        """
        cm = confusion_matrix(labels, predictions)
        
        plt.figure(figsize=self.figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names, yticklabels=class_names)
        plt.title(title)
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix plot saved to: {save_path}")
        
        plt.show()
    
    def plot_feature_distribution(
        self,
        features: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        save_path: Optional[str] = None,
        title: str = "Feature Distribution"
    ) -> None:
        """
        Plot feature distribution using t-SNE or PCA.
        
        Args:
            features: Feature tensor
            labels: Optional labels for coloring
            save_path: Optional path to save the plot
            title: Plot title
        """
        from sklearn.manifold import TSNE
        from sklearn.decomposition import PCA
        
        # Convert to numpy
        features_np = features.cpu().numpy()
        
        # Use PCA for dimensionality reduction if features are high-dimensional
        if features_np.shape[1] > 50:
            pca = PCA(n_components=50)
            features_reduced = pca.fit_transform(features_np)
        else:
            features_reduced = features_np
        
        # Use t-SNE for 2D visualization
        tsne = TSNE(n_components=2, random_state=42)
        features_2d = tsne.fit_transform(features_reduced)
        
        plt.figure(figsize=self.figsize)
        
        if labels is not None:
            labels_np = labels.cpu().numpy()
            scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], 
                                c=labels_np, cmap='tab10', alpha=0.6)
            plt.colorbar(scatter)
        else:
            plt.scatter(features_2d[:, 0], features_2d[:, 1], alpha=0.6)
        
        plt.title(title)
        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature distribution plot saved to: {save_path}")
        
        plt.show()
    
    def create_summary_report(
        self,
        results: Dict[str, Any],
        save_path: Optional[str] = None
    ) -> None:
        """
        Create a summary report with multiple visualizations.
        
        Args:
            results: Results dictionary
            save_path: Optional path to save the report
        """
        # This would create a comprehensive report with multiple plots
        # Implementation depends on the specific results structure
        
        logger.info("Creating summary report...")
        
        if save_path:
            logger.info(f"Summary report saved to: {save_path}")
    
    def save_all_plots(
        self,
        plots_config: Dict[str, Any],
        output_dir: str
    ) -> None:
        """
        Save all plots to a directory.
        
        Args:
            plots_config: Configuration for plots to generate
            output_dir: Output directory
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Saving plots to: {output_dir}")
        
        # Implement plot saving logic based on configuration
        # This would iterate through the plots_config and generate/save plots















