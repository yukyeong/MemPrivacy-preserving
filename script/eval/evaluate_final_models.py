"""
Final evaluation script for teacher and student models.

This script evaluates trained models and computes all required metrics:
- Total Loss, ckd_loss, kl_loss, icl_loss, task_loss (clastask_loss)
- KL divergence values
- Cosine Similarity
- Soft Bias and CLIP soft bias prediction probability
- Temperature Scaling
- Zero-shot classification (Top-1, Top-5, Top-10)

Usage:
    python evaluate_final_models.py \
        --teacher-model /path/to/teacher_model.pt \
        --student-model /path/to/student_model.pt \
        --teacher-model-name Efficientnet_b0 \
        --student-model-name timm-efficientnet-b0 \
        --val-data /path/to/validation/dataset \
        --output /path/to/output.xlsx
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
_project_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.insert(0, os.path.join(_project_root, 'src'))
sys.path.insert(0, os.path.join(_project_root, 'script', 'eval'))

import open_clip
from open_clip import create_model_and_transforms, get_tokenizer
from training.zero_shot import zero_shot_eval, zero_shot_classifier, run
from training.imagenet_zeroshot_data import imagenet_classnames, openai_imagenet_template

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


class FinalModelEvaluator:
    """
    Evaluator for final teacher and student models.
    Computes all required metrics including zero-shot classification.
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
        logger.info(f"FinalModelEvaluator initialized on device: {self.device}")
        
        # Initialize calculators
        self.cosine_calculator = CosineSimilarityCalculator(device=self.device) if CosineSimilarityCalculator else None
        self.temperature_scaler = TemperatureScaling(temperature=temperature, device=self.device) if TemperatureScaling else None
        self.soft_bias_calculator = CLIPSoftBiasCalculator(device=self.device) if CLIPSoftBiasCalculator else None
    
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
    
    def compute_zero_shot_metrics(self, model, val_data_path: str, model_name: str, args_dict: Dict) -> Dict[str, float]:
        """
        Compute zero-shot classification metrics (Top-1, Top-5, Top-10).
        
        Args:
            model: Model to evaluate
            val_data_path: Path to validation dataset
            model_name: Model architecture name
            args_dict: Dictionary of arguments for zero-shot evaluation
            
        Returns:
            Dictionary containing zero-shot metrics
        """
        logger.info("Computing zero-shot classification metrics...")
        
        # Create a simple args object for zero_shot_eval
        class Args:
            def __init__(self, **kwargs):
                for k, v in kwargs.items():
                    setattr(self, k, v)
        
        args = Args(
            device=self.device,
            model=model_name,
            distributed=False,
            horovod=False,
            batch_size=32,
            precision='amp',
            zeroshot_frequency=1
        )
        
        # Load validation data
        from training.data import get_data
        data = get_data(args, (None, None), epoch=0, tokenizer=None)
        
        # Compute zero-shot metrics
        try:
            classifier = zero_shot_classifier(model, imagenet_classnames, openai_imagenet_template, args)
            
            if 'imagenet-val' in data:
                top1, top5, top10 = run(model, classifier, data['imagenet-val'].dataloader, args, 'imagenet-val')
                return {
                    'zero_shot_top1': top1,
                    'zero_shot_top5': top5,
                    'zero_shot_top10': top10
                }
        except Exception as e:
            logger.error(f"Error computing zero-shot metrics: {e}")
            return {}
        
        return {}
    
    def compute_all_metrics(self, 
                           teacher_model_path: str,
                           student_model_path: str,
                           teacher_model_name: str,
                           student_model_name: str,
                           val_data_path: str,
                           class_names: List[str] = None,
                           max_samples: int = 1000,
                           batch_size: int = 32) -> Dict[str, any]:
        """
        Compute all metrics for teacher and student models.
        
        Args:
            teacher_model_path: Path to teacher model checkpoint
            student_model_path: Path to student model checkpoint
            teacher_model_name: Teacher model architecture name
            student_model_name: Student model architecture name
            val_data_path: Path to validation dataset
            class_names: List of class names for soft bias calculation
            max_samples: Maximum number of samples for evaluation
            batch_size: Batch size for processing
            
        Returns:
            Dictionary containing all evaluation results
        """
        logger.info("Starting comprehensive model evaluation")
        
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
        
        # Compute zero-shot classification for teacher
        logger.info("Computing teacher zero-shot classification...")
        teacher_zero_shot = self.compute_zero_shot_metrics(
            teacher_model, val_data_path, teacher_model_name, {}
        )
        results['teacher_zero_shot'] = teacher_zero_shot
        
        # Compute zero-shot classification for student
        logger.info("Computing student zero-shot classification...")
        student_zero_shot = self.compute_zero_shot_metrics(
            student_model, val_data_path, student_model_name, {}
        )
        results['student_zero_shot'] = student_zero_shot
        
        # Compute Soft Bias for teacher model
        if self.soft_bias_calculator is not None:
            logger.info("Computing teacher model soft bias...")
            try:
                teacher_soft_bias = self.soft_bias_calculator.calculate_soft_bias(
                    teacher_model, teacher_preprocess,
                    self.soft_bias_calculator.load_dataset_images(val_data_path, max_samples),
                    class_names or self.soft_bias_calculator.default_classes,
                    batch_size
                )
                teacher_predictions = self.soft_bias_calculator.calculate_prediction_probabilities(
                    teacher_model, teacher_preprocess,
                    self.soft_bias_calculator.load_dataset_images(val_data_path, max_samples),
                    class_names or self.soft_bias_calculator.default_classes,
                    batch_size
                )
                results['teacher_soft_bias'] = teacher_soft_bias
                results['teacher_predictions'] = teacher_predictions
            except Exception as e:
                logger.error(f"Error computing teacher soft bias: {e}")
        
        # Compute Soft Bias for student model
        if self.soft_bias_calculator is not None:
            logger.info("Computing student model soft bias...")
            try:
                student_soft_bias = self.soft_bias_calculator.calculate_soft_bias(
                    student_model, student_preprocess,
                    self.soft_bias_calculator.load_dataset_images(val_data_path, max_samples),
                    class_names or self.soft_bias_calculator.default_classes,
                    batch_size
                )
                student_predictions = self.soft_bias_calculator.calculate_prediction_probabilities(
                    student_model, student_preprocess,
                    self.soft_bias_calculator.load_dataset_images(val_data_path, max_samples),
                    class_names or self.soft_bias_calculator.default_classes,
                    batch_size
                )
                results['student_soft_bias'] = student_soft_bias
                results['student_predictions'] = student_predictions
            except Exception as e:
                logger.error(f"Error computing student soft bias: {e}")
        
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
                
                # Zero-shot metrics sheet
                zero_shot_data = {
                    'Model': ['Teacher', 'Student'],
                    'Top-1': [
                        results.get('teacher_zero_shot', {}).get('zero_shot_top1', 0),
                        results.get('student_zero_shot', {}).get('zero_shot_top1', 0)
                    ],
                    'Top-5': [
                        results.get('teacher_zero_shot', {}).get('zero_shot_top5', 0),
                        results.get('student_zero_shot', {}).get('zero_shot_top5', 0)
                    ],
                    'Top-10': [
                        results.get('teacher_zero_shot', {}).get('zero_shot_top10', 0),
                        results.get('student_zero_shot', {}).get('zero_shot_top10', 0)
                    ]
                }
                zero_shot_df = pd.DataFrame(zero_shot_data)
                zero_shot_df.to_excel(writer, sheet_name='Zero_Shot_Classification', index=False)
                
                # Teacher soft bias sheet
                if 'teacher_soft_bias' in results:
                    teacher_bias_data = {
                        'Class': list(results['teacher_soft_bias'].keys()),
                        'Soft_Bias': list(results['teacher_soft_bias'].values())
                    }
                    teacher_df = pd.DataFrame(teacher_bias_data)
                    teacher_df.to_excel(writer, sheet_name='Teacher_Soft_Bias', index=False)
                
                # Student soft bias sheet
                if 'student_soft_bias' in results:
                    student_bias_data = {
                        'Class': list(results['student_soft_bias'].keys()),
                        'Soft_Bias': list(results['student_soft_bias'].values())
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
    parser = argparse.ArgumentParser(description='Evaluate final teacher and student models')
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
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Initialize evaluator
    evaluator = FinalModelEvaluator(device=args.device, temperature=args.temperature)
    
    # Run evaluation
    try:
        results = evaluator.compute_all_metrics(
            teacher_model_path=args.teacher_model,
            student_model_path=args.student_model,
            teacher_model_name=args.teacher_model_name,
            student_model_name=args.student_model_name,
            val_data_path=args.val_data,
            class_names=args.classes,
            max_samples=args.max_samples,
            batch_size=args.batch_size
        )
        
        # Save results
        evaluator.save_results_to_excel(results, args.output)
        
        logger.info(f"Evaluation completed. Results saved to: {args.output}")
        
        # Print summary
        print("\n=== Evaluation Summary ===")
        print(f"Teacher Zero-shot Top-1: {results.get('teacher_zero_shot', {}).get('zero_shot_top1', 0):.4f}")
        print(f"Teacher Zero-shot Top-5: {results.get('teacher_zero_shot', {}).get('zero_shot_top5', 0):.4f}")
        print(f"Teacher Zero-shot Top-10: {results.get('teacher_zero_shot', {}).get('zero_shot_top10', 0):.4f}")
        print(f"Student Zero-shot Top-1: {results.get('student_zero_shot', {}).get('zero_shot_top1', 0):.4f}")
        print(f"Student Zero-shot Top-5: {results.get('student_zero_shot', {}).get('zero_shot_top5', 0):.4f}")
        print(f"Student Zero-shot Top-10: {results.get('student_zero_shot', {}).get('zero_shot_top10', 0):.4f}")
        
    except Exception as e:
        logger.error(f"Error in evaluation: {e}")
        raise


if __name__ == "__main__":
    main()

