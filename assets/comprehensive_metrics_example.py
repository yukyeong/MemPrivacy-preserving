"""
Comprehensive Metrics Example

This script demonstrates how to use all the metrics calculation modules
for evaluating knowledge distillation defense, zero-shot tasks, and MIA attacks.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import logging
import os
from datetime import datetime

# Import our custom metrics modules
from kd_defense_evaluate_metrics import KDDefenseMetrics
from zero_shot_classification_metrics import ZeroShotClassificationMetrics
from zero_shot_image_text_retrieval_metrics import ZeroShotImageTextRetrievalMetrics
from mia_evaluate_metrics import MIAEvaluateMetrics

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ComprehensiveMetricsExample:
    """
    Example class demonstrating comprehensive metrics evaluation.
    """
    
    def __init__(self, device: str = 'cuda'):
        """
        Initialize the comprehensive metrics example.
        
        Args:
            device: Device to run computations on
        """
        self.device = device
        
        # Initialize all metrics calculators
        self.kd_metrics = KDDefenseMetrics(device)
        self.classification_metrics = ZeroShotClassificationMetrics(device)
        self.retrieval_metrics = ZeroShotImageTextRetrievalMetrics(device)
        self.mia_metrics = MIAEvaluateMetrics(device)
    
    def run_comprehensive_evaluation(
        self,
        teacher_model: nn.Module,
        student_model: nn.Module,
        attack_model: Any,
        dataloader: torch.utils.data.DataLoader,
        member_dataloader: torch.utils.data.DataLoader,
        non_member_dataloader: torch.utils.data.DataLoader,
        class_names: List[str],
        templates: List[str],
        experiment_name: str = "comprehensive_evaluation"
    ) -> Dict[str, Dict[str, float]]:
        """
        Run comprehensive evaluation using all metrics modules.
        
        Args:
            teacher_model: Teacher model for knowledge distillation
            student_model: Student model for knowledge distillation
            attack_model: Trained MIA attack model
            dataloader: DataLoader for general evaluation
            member_dataloader: DataLoader for member samples
            non_member_dataloader: DataLoader for non-member samples
            class_names: List of class names for zero-shot classification
            templates: List of text templates for zero-shot classification
            experiment_name: Name of the experiment
            
        Returns:
            Dictionary containing all evaluation results
        """
        logger.info(f"Starting comprehensive evaluation: {experiment_name}")
        
        all_results = {}
        
        # 1. Knowledge Distillation Defense Metrics
        logger.info("Evaluating Knowledge Distillation Defense...")
        kd_results = self.kd_metrics.evaluate_kd_defense(
            teacher_model=teacher_model,
            student_model=student_model,
            dataloader=dataloader,
            experiment_name=f"{experiment_name}_kd_defense"
        )
        all_results['kd_defense'] = kd_results
        
        # 2. Zero-shot Classification Metrics
        logger.info("Evaluating Zero-shot Classification...")
        classification_results = self.classification_metrics.evaluate_zero_shot_classification(
            model=student_model,
            dataloader=dataloader,
            class_names=class_names,
            templates=templates,
            experiment_name=f"{experiment_name}_zero_shot_classification"
        )
        all_results['zero_shot_classification'] = classification_results
        
        # 3. Zero-shot Image-Text Retrieval Metrics
        logger.info("Evaluating Zero-shot Image-Text Retrieval...")
        retrieval_results = self.retrieval_metrics.evaluate_zero_shot_retrieval(
            model=student_model,
            dataloader=dataloader,
            experiment_name=f"{experiment_name}_zero_shot_retrieval"
        )
        all_results['zero_shot_retrieval'] = retrieval_results
        
        # 4. MIA Attack Evaluation Metrics
        logger.info("Evaluating MIA Attack...")
        mia_results = self.mia_metrics.evaluate_mia_attack(
            attack_model=attack_model,
            target_model=student_model,
            member_dataloader=member_dataloader,
            non_member_dataloader=non_member_dataloader,
            experiment_name=f"{experiment_name}_mia_attack"
        )
        all_results['mia_attack'] = mia_results
        
        # 5. Create comprehensive summary
        summary_results = self._create_comprehensive_summary(all_results, experiment_name)
        all_results['summary'] = summary_results
        
        logger.info(f"Comprehensive evaluation completed: {experiment_name}")
        
        return all_results
    
    def _create_comprehensive_summary(
        self,
        all_results: Dict[str, Dict[str, float]],
        experiment_name: str
    ) -> Dict[str, float]:
        """
        Create a comprehensive summary of all evaluation results.
        
        Args:
            all_results: Dictionary containing all evaluation results
            experiment_name: Name of the experiment
            
        Returns:
            Dictionary containing summary metrics
        """
        summary = {}
        
        # Extract key metrics from each evaluation type
        if 'kd_defense' in all_results:
            kd_metrics = all_results['kd_defense']
            summary['kd_kl_divergence'] = kd_metrics.get('kl_divergence', 0.0)
            summary['kd_feature_alignment'] = kd_metrics.get('image_feature_mse', 0.0)
            summary['kd_temperature_scaling'] = kd_metrics.get('temperature', 4.0)
        
        if 'zero_shot_classification' in all_results:
            classification_metrics = all_results['zero_shot_classification']
            summary['classification_top1_accuracy'] = classification_metrics.get('top_1_accuracy', 0.0)
            summary['classification_top5_accuracy'] = classification_metrics.get('top_5_accuracy', 0.0)
            summary['classification_mean_confidence'] = classification_metrics.get('mean_confidence', 0.0)
        
        if 'zero_shot_retrieval' in all_results:
            retrieval_metrics = all_results['zero_shot_retrieval']
            summary['retrieval_i2t_r1'] = retrieval_metrics.get('image_to_text_recall_at_1', 0.0)
            summary['retrieval_i2t_r5'] = retrieval_metrics.get('image_to_text_recall_at_5', 0.0)
            summary['retrieval_t2i_r1'] = retrieval_metrics.get('text_to_image_recall_at_1', 0.0)
            summary['retrieval_t2i_r5'] = retrieval_metrics.get('text_to_image_recall_at_5', 0.0)
            summary['retrieval_mrr'] = retrieval_metrics.get('mrr', 0.0)
        
        if 'mia_attack' in all_results:
            mia_metrics = all_results['mia_attack']
            summary['mia_attack_accuracy'] = mia_metrics.get('accuracy', 0.0)
            summary['mia_attack_auc'] = mia_metrics.get('auc', 0.0)
            summary['mia_privacy_protection'] = mia_metrics.get('privacy_protection_auc', 0.0)
            summary['mia_defense_effectiveness'] = mia_metrics.get('defense_effectiveness', 0.0)
        
        # Compute overall performance score
        performance_score = self._compute_overall_performance_score(summary)
        summary['overall_performance_score'] = performance_score
        
        # Add experiment metadata
        summary['experiment_name'] = experiment_name
        summary['evaluation_timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        return summary
    
    def _compute_overall_performance_score(
        self,
        summary: Dict[str, float]
    ) -> float:
        """
        Compute overall performance score combining all metrics.
        
        Args:
            summary: Dictionary containing summary metrics
            
        Returns:
            Overall performance score
        """
        # Weighted combination of key metrics
        weights = {
            'classification_top1_accuracy': 0.25,
            'retrieval_i2t_r1': 0.15,
            'retrieval_t2i_r1': 0.15,
            'mia_privacy_protection': 0.25,
            'kd_feature_alignment': 0.20  # Lower is better, so we'll invert it
        }
        
        score = 0.0
        total_weight = 0.0
        
        for metric, weight in weights.items():
            if metric in summary:
                value = summary[metric]
                
                # Invert feature alignment (MSE - lower is better)
                if metric == 'kd_feature_alignment':
                    value = max(0.0, 1.0 - value)  # Convert MSE to similarity score
                
                score += value * weight
                total_weight += weight
        
        return score / total_weight if total_weight > 0 else 0.0
    
    def save_comprehensive_results(
        self,
        all_results: Dict[str, Dict[str, float]],
        experiment_name: str
    ) -> str:
        """
        Save comprehensive results to Excel file.
        
        Args:
            all_results: Dictionary containing all evaluation results
            experiment_name: Name of the experiment
            
        Returns:
            Path to saved Excel file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{experiment_name}_comprehensive_results_{timestamp}.xlsx"
        
        # Create results directory if it doesn't exist
        results_dir = "[path/to/MemPrivacy-preserving/]results"
        os.makedirs(results_dir, exist_ok=True)
        filepath = os.path.join(results_dir, filename)
        
        # Create Excel writer
        with pd.ExcelWriter(filepath, engine='openpyxl') as writer:
            # Save each evaluation type to separate sheet
            for eval_type, metrics in all_results.items():
                df = pd.DataFrame(list(metrics.items()), columns=['Metric', 'Value'])
                df['Evaluation_Type'] = eval_type
                df['Experiment'] = experiment_name
                df['Timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                
                # Clean sheet name (Excel sheet names have restrictions)
                sheet_name = eval_type.replace('_', ' ').title()[:31]  # Max 31 chars
                df.to_excel(writer, sheet_name=sheet_name, index=False)
            
            # Create summary sheet
            if 'summary' in all_results:
                summary_df = pd.DataFrame(
                    list(all_results['summary'].items()), 
                    columns=['Metric', 'Value']
                )
                summary_df['Experiment'] = experiment_name
                summary_df['Timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                summary_df.to_excel(writer, sheet_name='Summary', index=False)
        
        logger.info(f"Comprehensive results saved to: {filepath}")
        return filepath


def create_dummy_models_and_data():
    """
    Create dummy models and data for demonstration purposes.
    
    Returns:
        Tuple of (teacher_model, student_model, attack_model, dataloader, ...)
    """
    # Create dummy models
    class DummyCLIPModel(nn.Module):
        def __init__(self, feature_dim=512):
            super().__init__()
            self.feature_dim = feature_dim
            self.image_encoder = nn.Linear(3*224*224, feature_dim)
            self.text_encoder = nn.Linear(512, feature_dim)
        
        def encode_image(self, images):
            batch_size = images.size(0)
            images_flat = images.view(batch_size, -1)
            return F.normalize(self.image_encoder(images_flat), dim=-1)
        
        def encode_text(self, texts):
            return F.normalize(self.text_encoder(texts), dim=-1)
    
    teacher_model = DummyCLIPModel(512)
    student_model = DummyCLIPModel(512)
    
    # Create dummy attack model
    class DummyAttackModel:
        def __init__(self):
            self.trained = True
        
        def predict_proba(self, features):
            # Return random probabilities
            batch_size = features.shape[0]
            prob_member = np.random.beta(2, 1, batch_size)
            prob_non_member = 1 - prob_member
            return np.column_stack([prob_non_member, prob_member])
        
        def predict(self, features):
            proba = self.predict_proba(features)
            return (proba[:, 1] > 0.5).astype(int)
    
    attack_model = DummyAttackModel()
    
    # Create dummy data
    batch_size = 32
    num_batches = 10
    
    class DummyDataset(torch.utils.data.Dataset):
        def __init__(self, num_samples, is_member=False):
            self.num_samples = num_samples
            self.is_member = is_member
        
        def __len__(self):
            return self.num_samples
        
        def __getitem__(self, idx):
            # Create dummy image and text
            image = torch.randn(3, 224, 224)
            text = torch.randn(512)
            label = torch.randint(0, 1000, (1,)).item()
            return image, text, label
    
    # Create dataloaders
    dataset = DummyDataset(batch_size * num_batches)
    member_dataset = DummyDataset(batch_size * num_batches, is_member=True)
    non_member_dataset = DummyDataset(batch_size * num_batches, is_member=False)
    
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)
    member_dataloader = torch.utils.data.DataLoader(member_dataset, batch_size=batch_size, shuffle=False)
    non_member_dataloader = torch.utils.data.DataLoader(non_member_dataset, batch_size=batch_size, shuffle=False)
    
    # Create dummy class names and templates
    class_names = [f"class_{i}" for i in range(1000)]
    templates = [
        "a photo of a {}",
        "a picture of a {}",
        "an image of a {}"
    ]
    
    return (
        teacher_model, student_model, attack_model,
        dataloader, member_dataloader, non_member_dataloader,
        class_names, templates
    )


def main():
    """Main function demonstrating comprehensive metrics evaluation."""
    logger.info("Starting comprehensive metrics evaluation example...")
    
    # Create dummy models and data
    (
        teacher_model, student_model, attack_model,
        dataloader, member_dataloader, non_member_dataloader,
        class_names, templates
    ) = create_dummy_models_and_data()
    
    # Initialize comprehensive metrics example
    comprehensive_example = ComprehensiveMetricsExample()
    
    # Run comprehensive evaluation
    results = comprehensive_example.run_comprehensive_evaluation(
        teacher_model=teacher_model,
        student_model=student_model,
        attack_model=attack_model,
        dataloader=dataloader,
        member_dataloader=member_dataloader,
        non_member_dataloader=non_member_dataloader,
        class_names=class_names,
        templates=templates,
        experiment_name="comprehensive_metrics_demo"
    )
    
    # Print summary results
    logger.info("Comprehensive Evaluation Results:")
    logger.info("=" * 50)
    
    for eval_type, metrics in results.items():
        logger.info(f"\n{eval_type.upper()}:")
        logger.info("-" * 30)
        for metric, value in metrics.items():
            if isinstance(value, (int, float)):
                logger.info(f"{metric}: {value:.4f}")
    
    # Save comprehensive results
    filepath = comprehensive_example.save_comprehensive_results(
        results, "comprehensive_metrics_demo"
    )
    
    logger.info(f"\nAll results saved to: {filepath}")
    logger.info("Comprehensive metrics evaluation example completed!")


if __name__ == "__main__":
    main()







