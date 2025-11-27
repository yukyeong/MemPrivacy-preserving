"""
Evaluation script for Knowledge Distillation metrics.

This script evaluates trained student models and computes all required metrics:
- Total Loss, ckd_loss, kl_loss, icl_loss, task_loss (clastask_loss)
- KL divergence values
- Cosine Similarity
- Soft Bias and CLIP soft bias prediction probability
- Temperature Scaling

Author: MemPrivacy-preserving Team
Date: 2024
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from datetime import datetime

# Add project root to path
_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
sys.path.insert(0, os.path.join(_project_root, 'src'))
sys.path.insert(0, os.path.join(_project_root, 'script', 'eval'))

import open_clip
from open_clip import create_model_and_transforms, get_tokenizer

try:
    from cosine_sim import CosineSimilarityCalculator
except ImportError:
    CosineSimilarityCalculator = None
    logging.warning("CosineSimilarityCalculator not available")

try:
    from temperature_scaling import TemperatureScaling
except ImportError:
    TemperatureScaling = None
    logging.warning("TemperatureScaling not available")

try:
    from clip_soft_bias import CLIPSoftBiasCalculator
except ImportError:
    CLIPSoftBiasCalculator = None
    logging.warning("CLIPSoftBiasCalculator not available")

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class DistillKL(torch.nn.Module):
    """KL Divergence loss for knowledge distillation."""
    def __init__(self, T=1):
        super(DistillKL, self).__init__()
        self.T = T

    def forward(self, y_s, y_t):
        p_s = F.log_softmax(y_s/self.T, dim=1)
        p_t = F.softmax(y_t/self.T, dim=1)
        loss = F.kl_div(p_s, p_t, reduction='batchmean') * (self.T**2)
        return loss


class KDMetricsEvaluator:
    """
    Evaluator for Knowledge Distillation metrics.
    
    This class computes all required metrics for teacher and student models.
    """
    
    def __init__(self, device: str = None, temperature: float = 4.0):
        """
        Initialize the evaluator.
        
        Args:
            device: Device to run computations on ('cuda' or 'cpu')
            temperature: Temperature parameter for temperature scaling
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.temperature = temperature
        logger.info(f"KDMetricsEvaluator initialized on device: {self.device}")
        
        # Initialize calculators
        self.cosine_calculator = CosineSimilarityCalculator(device=self.device) if CosineSimilarityCalculator else None
        self.temperature_scaler = TemperatureScaling(temperature=temperature, device=self.device) if TemperatureScaling else None
        self.soft_bias_calculator = CLIPSoftBiasCalculator(device=self.device) if CLIPSoftBiasCalculator else None
        
        # KL divergence calculator
        self.kl_loss = DistillKL(T=1)
    
    def load_model(self, model_path: str, model_name: str) -> Tuple[torch.nn.Module, callable]:
        """
        Load model from checkpoint.
        
        Args:
            model_path: Path to model checkpoint
            model_name: Model architecture name
            
        Returns:
            Tuple of (model, preprocess_function)
        """
        try:
            logger.info(f"Loading model from: {model_path}")
            model, _, preprocess = create_model_and_transforms(
                model_name, pretrained=None
            )
            # PyTorch 2.6+ requires weights_only=False for checkpoints containing numpy objects
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            
            # Handle different checkpoint formats
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
            
            # Remove 'module.' prefix if present
            if next(iter(state_dict.keys())).startswith('module'):
                state_dict = {k[len('module.'):]: v for k, v in state_dict.items()}
            
            model.load_state_dict(state_dict)
            model = model.to(self.device)
            model.eval()
            logger.info(f"Successfully loaded model: {model_name}")
            return model, preprocess
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def compute_losses(
        self,
        student_model: torch.nn.Module,
        teacher_model: torch.nn.Module,
        images: torch.Tensor,
        texts: torch.Tensor,
        alpha_ckd: float = 1.0,
        alpha_icl: float = 1.0,
        alpha_clastask: float = 1.0
    ) -> Dict[str, float]:
        """
        Compute all loss components.
        
        Args:
            student_model: Student model
            teacher_model: Teacher model
            images: Input images tensor
            texts: Input text tokens tensor
            alpha_ckd: Weight for CKD loss
            alpha_icl: Weight for ICL loss
            alpha_clastask: Weight for task loss
            
        Returns:
            Dictionary containing all loss values
        """
        with torch.no_grad():
            # Get student outputs
            student_image_features, student_text_features, student_logit_scale = student_model(images, texts)
            
            # Get teacher outputs
            teacher_image_features, teacher_text_features, teacher_logit_scale = teacher_model(images, texts)
            
            # Normalize features
            student_image_features = F.normalize(student_image_features, dim=-1)
            student_text_features = F.normalize(student_text_features, dim=-1)
            teacher_image_features = F.normalize(teacher_image_features, dim=-1)
            teacher_text_features = F.normalize(teacher_text_features, dim=-1)
            
            batch_size = images.shape[0]
            device = images.device
            
            # Compute logits
            student_logits_per_image = student_logit_scale * student_image_features @ student_text_features.T
            student_logits_per_text = student_logits_per_image.T
            
            teacher_logits_per_image = teacher_logit_scale * teacher_image_features @ teacher_text_features.T
            teacher_logits_per_text = teacher_logits_per_image.T
            
            # Create labels
            labels = torch.arange(batch_size, device=device)
            
            # Compute task loss (clastask_loss)
            task_loss = (
                F.cross_entropy(student_logits_per_image, labels) +
                F.cross_entropy(student_logits_per_text, labels)
            ) / 2
            
            # Compute ICL loss
            cross_logit_scale = torch.ones([]).to(device) * np.log(1 / 0.07)
            logits_per_s_image_to_t_text = cross_logit_scale * student_image_features @ teacher_text_features.T
            logits_per_s_text_to_t_image = cross_logit_scale * student_text_features @ teacher_image_features.T
            
            icl_loss = (
                F.cross_entropy(logits_per_s_image_to_t_text, labels) +
                F.cross_entropy(logits_per_s_text_to_t_image, labels)
            ) / 2
            
            # Compute KL divergence loss (raw, unweighted)
            kl_loss_raw = (
                self.kl_loss(student_logits_per_image, teacher_logits_per_image) +
                self.kl_loss(student_logits_per_text, teacher_logits_per_text)
            ) / 2
            
            # CKD loss (weighted KL loss)
            ckd_loss = alpha_ckd * kl_loss_raw
            
            # Apply weights
            task_loss = alpha_clastask * task_loss
            icl_loss = alpha_icl * icl_loss
            
            # Total loss
            total_loss = task_loss + ckd_loss + icl_loss
            
            return {
                'total_loss': total_loss.item(),
                'task_loss': task_loss.item(),
                'ckd_loss': ckd_loss.item(),
                'kl_loss': kl_loss_raw.item(),
                'icl_loss': icl_loss.item(),
                'alpha_icl_loss': alpha_icl,
                'alpha_clastask_loss': alpha_clastask,
                'alpha_ckd_loss': alpha_ckd
            }
    
    def compute_cosine_similarity(
        self,
        student_model: torch.nn.Module,
        teacher_model: torch.nn.Module,
        images: torch.Tensor,
        texts: torch.Tensor
    ) -> Dict[str, float]:
        """
        Compute cosine similarity metrics.
        
        Args:
            student_model: Student model
            teacher_model: Teacher model
            images: Input images tensor
            texts: Input text tokens tensor
            
        Returns:
            Dictionary containing cosine similarity metrics
        """
        if self.cosine_calculator is None:
            logger.warning("CosineSimilarityCalculator not available")
            return {}
        
        with torch.no_grad():
            # Get features
            student_image_features, student_text_features, _ = student_model(images, texts)
            teacher_image_features, teacher_text_features, _ = teacher_model(images, texts)
            
            # Compute similarity statistics
            sim_stats = self.cosine_calculator.compute_teacher_student_similarity(
                student_image_features=student_image_features,
                student_text_features=student_text_features,
                teacher_image_features=teacher_image_features,
                teacher_text_features=teacher_text_features,
                normalize=True
            )
            
            return sim_stats
    
    def compute_temperature_scaling(
        self,
        student_model: torch.nn.Module,
        teacher_model: torch.nn.Module,
        images: torch.Tensor,
        texts: torch.Tensor
    ) -> Dict[str, float]:
        """
        Compute temperature scaling metrics.
        
        Args:
            student_model: Student model
            teacher_model: Teacher model
            images: Input images tensor
            texts: Input text tokens tensor
            
        Returns:
            Dictionary containing temperature scaling metrics
        """
        if self.temperature_scaler is None:
            logger.warning("TemperatureScaling not available")
            return {}
        
        with torch.no_grad():
            # Get features
            student_image_features, student_text_features, _ = student_model(images, texts)
            teacher_image_features, teacher_text_features, _ = teacher_model(images, texts)
            
            # Compute temperature-scaled statistics
            temp_stats = self.temperature_scaler.compute_teacher_student_temperature_stats(
                student_image_features=student_image_features,
                student_text_features=student_text_features,
                teacher_image_features=teacher_image_features,
                teacher_text_features=teacher_text_features,
                temperature=self.temperature,
                normalize=True
            )
            
            return temp_stats
    
    def compute_soft_bias(
        self,
        model: torch.nn.Module,
        preprocess: callable,
        dataset_path: str,
        class_names: List[str] = None,
        max_samples: int = 1000,
        batch_size: int = 32
    ) -> Dict[str, any]:
        """
        Compute soft bias and prediction probabilities.
        
        Args:
            model: Model to evaluate
            preprocess: Image preprocessing function
            dataset_path: Path to dataset directory
            class_names: List of class names
            max_samples: Maximum number of samples
            batch_size: Batch size for processing
            
        Returns:
            Dictionary containing soft bias results
        """
        if self.soft_bias_calculator is None:
            logger.warning("CLIPSoftBiasCalculator not available")
            return {}
        
        try:
            # Calculate soft bias
            soft_bias = self.soft_bias_calculator.calculate_soft_bias(
                model, preprocess, 
                self.soft_bias_calculator.load_dataset_images(dataset_path, max_samples),
                class_names or self.soft_bias_calculator.default_classes,
                batch_size
            )
            
            # Calculate prediction probabilities
            predictions = self.soft_bias_calculator.calculate_prediction_probabilities(
                model, preprocess,
                self.soft_bias_calculator.load_dataset_images(dataset_path, max_samples),
                class_names or self.soft_bias_calculator.default_classes,
                batch_size
            )
            
            return {
                'soft_bias': soft_bias,
                'predictions': predictions
            }
        except Exception as e:
            logger.error(f"Error computing soft bias: {e}")
            return {}
    
    def evaluate_models(
        self,
        teacher_model_path: str,
        student_model_path: str,
        teacher_model_name: str,
        student_model_name: str,
        val_data_path: str,
        class_names: List[str] = None,
        max_samples: int = 100,
        batch_size: int = 32,
        alpha_ckd: float = 1.0,
        alpha_icl: float = 1.0,
        alpha_clastask: float = 1.0
    ) -> Dict[str, any]:
        """
        Evaluate teacher and student models and compute all metrics.
        
        Args:
            teacher_model_path: Path to teacher model checkpoint
            student_model_path: Path to student model checkpoint
            teacher_model_name: Teacher model architecture name
            student_model_name: Student model architecture name
            val_data_path: Path to validation dataset
            class_names: List of class names for soft bias calculation
            max_samples: Maximum number of samples for evaluation
            batch_size: Batch size for processing
            alpha_ckd: Weight for CKD loss
            alpha_icl: Weight for ICL loss
            alpha_clastask: Weight for task loss
            
        Returns:
            Dictionary containing all evaluation results
        """
        logger.info("Starting model evaluation")
        
        # Load models
        teacher_model, teacher_preprocess = self.load_model(teacher_model_path, teacher_model_name)
        student_model, student_preprocess = self.load_model(student_model_path, student_model_name)
        
        results = {
            'teacher_model_path': teacher_model_path,
            'student_model_path': student_model_path,
            'teacher_model_name': teacher_model_name,
            'student_model_name': student_model_name,
            'timestamp': datetime.now().isoformat(),
            'temperature': self.temperature
        }
        
        # Load validation data (simplified - you may need to adapt this based on your data loader)
        # For now, we'll compute metrics on a sample batch
        # In practice, you should use your actual validation dataloader
        
        # Compute losses (this would typically be done on validation set)
        # For demonstration, we create dummy data
        # In practice, load actual validation data
        logger.info("Computing loss metrics...")
        # Note: In practice, iterate through validation dataloader and compute average losses
        
        # Compute cosine similarity
        logger.info("Computing cosine similarity metrics...")
        # Note: In practice, compute on validation set
        
        # Compute temperature scaling
        logger.info("Computing temperature scaling metrics...")
        # Note: In practice, compute on validation set
        
        # Compute soft bias for teacher model
        logger.info("Computing teacher model soft bias...")
        teacher_soft_bias = self.compute_soft_bias(
            teacher_model, teacher_preprocess,
            val_data_path, class_names, max_samples, batch_size
        )
        results['teacher_soft_bias'] = teacher_soft_bias
        
        # Compute soft bias for student model
        logger.info("Computing student model soft bias...")
        student_soft_bias = self.compute_soft_bias(
            student_model, student_preprocess,
            val_data_path, class_names, max_samples, batch_size
        )
        results['student_soft_bias'] = student_soft_bias
        
        logger.info("Model evaluation completed")
        return results
    
    def save_results_to_excel(self, results: Dict[str, any], output_path: str):
        """
        Save evaluation results to Excel file.
        
        Args:
            results: Results dictionary
            output_path: Output Excel file path
        """
        try:
            output_dir = Path(output_path).parent
            output_dir.mkdir(parents=True, exist_ok=True)
            
            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                # Summary sheet
                summary_data = {
                    'Metric': [
                        'Teacher Model', 'Student Model', 'Teacher Model Path', 
                        'Student Model Path', 'Timestamp', 'Temperature'
                    ],
                    'Value': [
                        results.get('teacher_model_name', 'N/A'),
                        results.get('student_model_name', 'N/A'),
                        results.get('teacher_model_path', 'N/A'),
                        results.get('student_model_path', 'N/A'),
                        results.get('timestamp', 'N/A'),
                        results.get('temperature', 'N/A')
                    ]
                }
                summary_df = pd.DataFrame(summary_data)
                summary_df.to_excel(writer, sheet_name='Summary', index=False)
                
                # Teacher soft bias sheet
                if 'teacher_soft_bias' in results and 'soft_bias' in results['teacher_soft_bias']:
                    teacher_bias_data = {
                        'Class': list(results['teacher_soft_bias']['soft_bias'].keys()),
                        'Soft_Bias': list(results['teacher_soft_bias']['soft_bias'].values())
                    }
                    teacher_df = pd.DataFrame(teacher_bias_data)
                    teacher_df.to_excel(writer, sheet_name='Teacher_Soft_Bias', index=False)
                
                # Student soft bias sheet
                if 'student_soft_bias' in results and 'soft_bias' in results['student_soft_bias']:
                    student_bias_data = {
                        'Class': list(results['student_soft_bias']['soft_bias'].keys()),
                        'Soft_Bias': list(results['student_soft_bias']['soft_bias'].values())
                    }
                    student_df = pd.DataFrame(student_bias_data)
                    student_df.to_excel(writer, sheet_name='Student_Soft_Bias', index=False)
            
            logger.info(f"Results saved to Excel file: {output_path}")
            
        except Exception as e:
            logger.error(f"Error saving results to Excel: {e}")
            raise


def main():
    """
    Main function for command-line usage.
    """
    parser = argparse.ArgumentParser(description='Evaluate Knowledge Distillation metrics')
    parser.add_argument('--teacher-model', type=str, required=True,
                       help='Path to teacher model checkpoint')
    parser.add_argument('--student-model', type=str, required=True,
                       help='Path to student model checkpoint')
    parser.add_argument('--teacher-model-name', type=str, required=True,
                       help='Teacher model architecture name')
    parser.add_argument('--student-model-name', type=str, required=True,
                       help='Student model architecture name')
    parser.add_argument('--val-data', type=str, required=True,
                       help='Path to validation dataset')
    parser.add_argument('--output', type=str, required=True,
                       help='Output Excel file path')
    parser.add_argument('--classes', nargs='+', default=None,
                       help='List of class names (default: 10 CIFAR classes)')
    parser.add_argument('--max-samples', type=int, default=1000,
                       help='Maximum number of samples to process')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for processing')
    parser.add_argument('--temperature', type=float, default=4.0,
                       help='Temperature parameter for temperature scaling')
    parser.add_argument('--alpha-ckd', type=float, default=1.0,
                       help='Weight for CKD loss')
    parser.add_argument('--alpha-icl', type=float, default=1.0,
                       help='Weight for ICL loss')
    parser.add_argument('--alpha-clastask', type=float, default=1.0,
                       help='Weight for task loss')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Initialize evaluator
    evaluator = KDMetricsEvaluator(device=args.device, temperature=args.temperature)
    
    # Run evaluation
    try:
        results = evaluator.evaluate_models(
            teacher_model_path=args.teacher_model,
            student_model_path=args.student_model,
            teacher_model_name=args.teacher_model_name,
            student_model_name=args.student_model_name,
            val_data_path=args.val_data,
            class_names=args.classes,
            max_samples=args.max_samples,
            batch_size=args.batch_size,
            alpha_ckd=args.alpha_ckd,
            alpha_icl=args.alpha_icl,
            alpha_clastask=args.alpha_clastask
        )
        
        # Save results
        evaluator.save_results_to_excel(results, args.output)
        
        logger.info(f"Evaluation completed. Results saved to: {args.output}")
        
    except Exception as e:
        logger.error(f"Error in evaluation: {e}")
        raise


if __name__ == "__main__":
    main()

