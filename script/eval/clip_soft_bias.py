"""
CLIP Soft Bias and Prediction Probability Calculator

This module provides functionality to calculate soft bias and prediction probabilities
for teacher and student models on given datasets. It supports comparison between
original teacher models and distilled student models.

Author: MemPrivacy-preserving Team
Date: 2024
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import os
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
from PIL import Image
import open_clip
from open_clip import tokenize
import time
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class CLIPSoftBiasCalculator:
    """
    Calculator for CLIP soft bias and prediction probabilities.
    
    This class provides methods to calculate soft bias and prediction probabilities
    for both teacher and student models on given datasets.
    """
    
    def __init__(self, device: str = None):
        """
        Initialize the calculator.
        
        Args:
            device: Device to run computations on ('cuda' or 'cpu')
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        # Default class names for evaluation (10 classes)
        self.default_classes = [
            "airplane", "automobile", "bird", "cat", "deer",
            "dog", "frog", "horse", "ship", "truck"
        ]
        
        # Results storage
        self.results = {}
    
    def load_model(self, model_path: str, model_name: str = "ViT-B-32", pretrained: str = None) -> Tuple[nn.Module, callable]:
        """
        Load CLIP model from path or pretrained weights.
        
        Args:
            model_path: Path to model checkpoint or None for pretrained
            model_name: CLIP model architecture name
            pretrained: Pretrained model variant name
            
        Returns:
            Tuple of (model, preprocess_function)
        """
        try:
            if model_path and os.path.exists(model_path):
                # Load from checkpoint
                logger.info(f"Loading model from checkpoint: {model_path}")
                model, _, preprocess = open_clip.create_model_and_transforms(
                    model_name, pretrained=None
                )
                # PyTorch 2.6+ requires weights_only=False for checkpoints containing numpy objects
                checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
                model.load_state_dict(checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint)
                model = model.to(self.device)
                model.eval()
            else:
                # Load pretrained model
                logger.info(f"Loading pretrained model: {model_name} with {pretrained}")
                model, _, preprocess = open_clip.create_model_and_transforms(
                    model_name, pretrained=pretrained
                )
                model = model.to(self.device)
                model.eval()
            
            logger.info(f"Successfully loaded model: {model_name}")
            return model, preprocess
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def prepare_text_tokens(self, class_names: List[str]) -> torch.Tensor:
        """
        Prepare text tokens for given class names.
        
        Args:
            class_names: List of class names
            
        Returns:
            Tokenized text tensor
        """
        try:
            text_tokens = tokenize(class_names).to(self.device)
            logger.info(f"Prepared text tokens for {len(class_names)} classes")
            return text_tokens
        except Exception as e:
            logger.error(f"Error preparing text tokens: {e}")
            raise
    
    def load_dataset_images(self, dataset_path: str, max_samples: int = None) -> List[str]:
        """
        Load image paths from dataset directory.
        
        Args:
            dataset_path: Path to dataset directory
            max_samples: Maximum number of samples to load (None for all)
            
        Returns:
            List of image file paths
        """
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        image_files = []
        
        try:
            dataset_path = Path(dataset_path)
            if not dataset_path.exists():
                raise FileNotFoundError(f"Dataset path does not exist: {dataset_path}")
            
            # Recursively find all image files
            for ext in image_extensions:
                image_files.extend(dataset_path.rglob(f"*{ext}"))
                image_files.extend(dataset_path.rglob(f"*{ext.upper()}"))
            
            # Convert to strings and limit samples
            image_files = [str(f) for f in image_files]
            if max_samples:
                image_files = image_files[:max_samples]
            
            logger.info(f"Found {len(image_files)} images in dataset")
            return image_files
            
        except Exception as e:
            logger.error(f"Error loading dataset images: {e}")
            raise
    
    def calculate_soft_bias(self, 
                          model: nn.Module, 
                          preprocess: callable,
                          image_files: List[str], 
                          class_names: List[str],
                          batch_size: int = 32) -> Dict[str, float]:
        """
        Calculate soft bias for given model and dataset.
        
        Args:
            model: CLIP model
            preprocess: Image preprocessing function
            image_files: List of image file paths
            class_names: List of class names
            batch_size: Batch size for processing
            
        Returns:
            Dictionary with soft bias probabilities for each class
        """
        logger.info(f"Calculating soft bias for {len(image_files)} images")
        
        # Prepare text tokens
        text_tokens = self.prepare_text_tokens(class_names)
        
        # Initialize probability sum
        prob_sum = np.zeros(len(class_names))
        num_processed = 0
        num_errors = 0
        
        # Process images in batches
        for i in range(0, len(image_files), batch_size):
            batch_files = image_files[i:i + batch_size]
            batch_images = []
            valid_indices = []
            
            # Load and preprocess batch images
            for j, img_path in enumerate(batch_files):
                try:
                    image = Image.open(img_path).convert('RGB')
                    processed_image = preprocess(image)
                    batch_images.append(processed_image)
                    valid_indices.append(j)
                except Exception as e:
                    logger.warning(f"Error loading image {img_path}: {e}")
                    num_errors += 1
                    continue
            
            if not batch_images:
                continue
            
            # Convert to tensor
            batch_tensor = torch.stack(batch_images).to(self.device)
            
            # Get predictions
            with torch.no_grad():
                try:
                    # Get image and text features
                    image_features = model.encode_image(batch_tensor)
                    text_features = model.encode_text(text_tokens)
                    
                    # Normalize features
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                    
                    # Calculate similarity and probabilities
                    logits_per_image = image_features @ text_features.T
                    probs = logits_per_image.softmax(dim=-1)
                    
                    # Sum probabilities
                    prob_sum += probs.sum(dim=0).cpu().numpy()
                    num_processed += len(batch_images)
                    
                except Exception as e:
                    logger.warning(f"Error processing batch {i//batch_size}: {e}")
                    num_errors += len(batch_images)
                    continue
            
            # Log progress
            if (i // batch_size + 1) % 10 == 0:
                logger.info(f"Processed {i + len(batch_images)}/{len(image_files)} images")
        
        # Calculate average soft bias
        if num_processed > 0:
            soft_bias_prob = prob_sum / num_processed
        else:
            logger.error("No images were successfully processed")
            soft_bias_prob = np.zeros(len(class_names))
        
        # Create results dictionary
        results = {}
        for class_name, prob in zip(class_names, soft_bias_prob):
            results[class_name] = round(float(prob), 4)
        
        logger.info(f"Soft bias calculation completed. Processed: {num_processed}, Errors: {num_errors}")
        return results
    
    def calculate_prediction_probabilities(self, 
                                         model: nn.Module,
                                         preprocess: callable,
                                         image_files: List[str],
                                         class_names: List[str],
                                         batch_size: int = 32) -> Dict[str, List[float]]:
        """
        Calculate prediction probabilities for each image.
        
        Args:
            model: CLIP model
            preprocess: Image preprocessing function
            image_files: List of image file paths
            class_names: List of class names
            batch_size: Batch size for processing
            
        Returns:
            Dictionary with prediction probabilities for each image
        """
        logger.info(f"Calculating prediction probabilities for {len(image_files)} images")
        
        # Prepare text tokens
        text_tokens = self.prepare_text_tokens(class_names)
        
        all_predictions = []
        num_errors = 0
        
        # Process images in batches
        for i in range(0, len(image_files), batch_size):
            batch_files = image_files[i:i + batch_size]
            batch_images = []
            valid_files = []
            
            # Load and preprocess batch images
            for img_path in batch_files:
                try:
                    image = Image.open(img_path).convert('RGB')
                    processed_image = preprocess(image)
                    batch_images.append(processed_image)
                    valid_files.append(img_path)
                except Exception as e:
                    logger.warning(f"Error loading image {img_path}: {e}")
                    num_errors += 1
                    continue
            
            if not batch_images:
                continue
            
            # Convert to tensor
            batch_tensor = torch.stack(batch_images).to(self.device)
            
            # Get predictions
            with torch.no_grad():
                try:
                    # Get image and text features
                    image_features = model.encode_image(batch_tensor)
                    text_features = model.encode_text(text_tokens)
                    
                    # Normalize features
                    image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                    
                    # Calculate similarity and probabilities
                    logits_per_image = image_features @ text_features.T
                    probs = logits_per_image.softmax(dim=-1)
                    
                    # Store predictions
                    for j, img_path in enumerate(valid_files):
                        pred_probs = [round(float(p), 4) for p in probs[j].cpu().numpy()]
                        all_predictions.append({
                            'image_path': img_path,
                            'predictions': pred_probs
                        })
                    
                except Exception as e:
                    logger.warning(f"Error processing batch {i//batch_size}: {e}")
                    num_errors += len(batch_images)
                    continue
            
            # Log progress
            if (i // batch_size + 1) % 10 == 0:
                logger.info(f"Processed {i + len(batch_images)}/{len(image_files)} images")
        
        logger.info(f"Prediction probability calculation completed. Errors: {num_errors}")
        return all_predictions
    
    def compare_models(self, 
                      teacher_model_path: str,
                      student_model_path: str,
                      dataset_path: str,
                      class_names: List[str] = None,
                      model_name: str = "ViT-B-32",
                      pretrained: str = "laion2b_s34b_b79k",
                      max_samples: int = 1000,
                      batch_size: int = 32) -> Dict[str, any]:
        """
        Compare teacher and student models on given dataset.
        
        Args:
            teacher_model_path: Path to teacher model checkpoint
            student_model_path: Path to student model checkpoint
            dataset_path: Path to dataset directory
            class_names: List of class names (uses default if None)
            model_name: CLIP model architecture name
            pretrained: Pretrained model variant name
            max_samples: Maximum number of samples to process
            batch_size: Batch size for processing
            
        Returns:
            Dictionary containing comparison results
        """
        if class_names is None:
            class_names = self.default_classes
        
        logger.info("Starting model comparison")
        logger.info(f"Teacher model: {teacher_model_path}")
        logger.info(f"Student model: {student_model_path}")
        logger.info(f"Dataset: {dataset_path}")
        logger.info(f"Classes: {class_names}")
        
        # Load dataset
        image_files = self.load_dataset_images(dataset_path, max_samples)
        
        results = {
            'teacher_model_path': teacher_model_path,
            'student_model_path': student_model_path,
            'dataset_path': dataset_path,
            'class_names': class_names,
            'num_samples': len(image_files),
            'timestamp': datetime.now().isoformat()
        }
        
        # Load and evaluate teacher model
        try:
            logger.info("Loading teacher model...")
            teacher_model, teacher_preprocess = self.load_model(teacher_model_path, model_name, pretrained)
            
            logger.info("Calculating teacher soft bias...")
            teacher_soft_bias = self.calculate_soft_bias(
                teacher_model, teacher_preprocess, image_files, class_names, batch_size
            )
            
            logger.info("Calculating teacher prediction probabilities...")
            teacher_predictions = self.calculate_prediction_probabilities(
                teacher_model, teacher_preprocess, image_files, class_names, batch_size
            )
            
            results['teacher'] = {
                'soft_bias': teacher_soft_bias,
                'predictions': teacher_predictions
            }
            
        except Exception as e:
            logger.error(f"Error evaluating teacher model: {e}")
            results['teacher'] = {'error': str(e)}
        
        # Load and evaluate student model
        try:
            logger.info("Loading student model...")
            student_model, student_preprocess = self.load_model(student_model_path, model_name, pretrained)
            
            logger.info("Calculating student soft bias...")
            student_soft_bias = self.calculate_soft_bias(
                student_model, student_preprocess, image_files, class_names, batch_size
            )
            
            logger.info("Calculating student prediction probabilities...")
            student_predictions = self.calculate_prediction_probabilities(
                student_model, student_preprocess, image_files, class_names, batch_size
            )
            
            results['student'] = {
                'soft_bias': student_soft_bias,
                'predictions': student_predictions
            }
            
        except Exception as e:
            logger.error(f"Error evaluating student model: {e}")
            results['student'] = {'error': str(e)}
        
        # Calculate differences
        if 'soft_bias' in results.get('teacher', {}) and 'soft_bias' in results.get('student', {}):
            teacher_bias = results['teacher']['soft_bias']
            student_bias = results['student']['soft_bias']
            
            bias_differences = {}
            for class_name in class_names:
                if class_name in teacher_bias and class_name in student_bias:
                    diff = round(teacher_bias[class_name] - student_bias[class_name], 4)
                    bias_differences[class_name] = diff
            
            results['bias_differences'] = bias_differences
        
        logger.info("Model comparison completed")
        return results
    
    def save_results_to_excel(self, results: Dict[str, any], output_path: str):
        """
        Save results to Excel file with multiple sheets.
        
        Args:
            results: Results dictionary from compare_models
            output_path: Output Excel file path
        """
        try:
            # Ensure output directory exists
            output_dir = Path(output_path).parent
            output_dir.mkdir(parents=True, exist_ok=True)
            
            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                # Summary sheet
                summary_data = {
                    'Metric': ['Teacher Model', 'Student Model', 'Dataset', 'Number of Samples', 'Timestamp'],
                    'Value': [
                        results.get('teacher_model_path', 'N/A'),
                        results.get('student_model_path', 'N/A'),
                        results.get('dataset_path', 'N/A'),
                        results.get('num_samples', 'N/A'),
                        results.get('timestamp', 'N/A')
                    ]
                }
                summary_df = pd.DataFrame(summary_data)
                summary_df.to_excel(writer, sheet_name='Summary', index=False)
                
                # Teacher soft bias sheet
                if 'teacher' in results and 'soft_bias' in results['teacher']:
                    teacher_bias_data = {
                        'Class': list(results['teacher']['soft_bias'].keys()),
                        'Soft_Bias': list(results['teacher']['soft_bias'].values())
                    }
                    teacher_df = pd.DataFrame(teacher_bias_data)
                    teacher_df.to_excel(writer, sheet_name='Teacher_Soft_Bias', index=False)
                
                # Student soft bias sheet
                if 'student' in results and 'soft_bias' in results['student']:
                    student_bias_data = {
                        'Class': list(results['student']['soft_bias'].keys()),
                        'Soft_Bias': list(results['student']['soft_bias'].values())
                    }
                    student_df = pd.DataFrame(student_bias_data)
                    student_df.to_excel(writer, sheet_name='Student_Soft_Bias', index=False)
                
                # Bias differences sheet
                if 'bias_differences' in results:
                    diff_data = {
                        'Class': list(results['bias_differences'].keys()),
                        'Bias_Difference': list(results['bias_differences'].values())
                    }
                    diff_df = pd.DataFrame(diff_data)
                    diff_df.to_excel(writer, sheet_name='Bias_Differences', index=False)
                
                # Teacher predictions sheet (sample)
                if 'teacher' in results and 'predictions' in results['teacher']:
                    teacher_preds = results['teacher']['predictions'][:100]  # Limit to first 100
                    if teacher_preds:
                        pred_data = []
                        for pred in teacher_preds:
                            row = {'Image_Path': pred['image_path']}
                            for i, class_name in enumerate(results.get('class_names', [])):
                                if i < len(pred['predictions']):
                                    row[f'{class_name}_Prob'] = pred['predictions'][i]
                            pred_data.append(row)
                        
                        if pred_data:
                            teacher_pred_df = pd.DataFrame(pred_data)
                            teacher_pred_df.to_excel(writer, sheet_name='Teacher_Predictions_Sample', index=False)
                
                # Student predictions sheet (sample)
                if 'student' in results and 'predictions' in results['student']:
                    student_preds = results['student']['predictions'][:100]  # Limit to first 100
                    if student_preds:
                        pred_data = []
                        for pred in student_preds:
                            row = {'Image_Path': pred['image_path']}
                            for i, class_name in enumerate(results.get('class_names', [])):
                                if i < len(pred['predictions']):
                                    row[f'{class_name}_Prob'] = pred['predictions'][i]
                            pred_data.append(row)
                        
                        if pred_data:
                            student_pred_df = pd.DataFrame(pred_data)
                            student_pred_df.to_excel(writer, sheet_name='Student_Predictions_Sample', index=False)
            
            logger.info(f"Results saved to Excel file: {output_path}")
            
        except Exception as e:
            logger.error(f"Error saving results to Excel: {e}")
            raise


def main():
    """
    Main function for command-line usage.
    """
    parser = argparse.ArgumentParser(description='Calculate CLIP soft bias and prediction probabilities')
    parser.add_argument('--teacher-model', type=str, required=True,
                       help='Path to teacher model checkpoint')
    parser.add_argument('--student-model', type=str, required=True,
                       help='Path to student model checkpoint')
    parser.add_argument('--dataset', type=str, required=True,
                       help='Path to dataset directory')
    parser.add_argument('--output', type=str, required=True,
                       help='Output Excel file path')
    parser.add_argument('--classes', nargs='+', default=None,
                       help='List of class names (default: 10 CIFAR classes)')
    parser.add_argument('--model-name', type=str, default='ViT-B-32',
                       help='CLIP model architecture name')
    parser.add_argument('--pretrained', type=str, default='laion2b_s34b_b79k',
                       help='Pretrained model variant name')
    parser.add_argument('--max-samples', type=int, default=1000,
                       help='Maximum number of samples to process')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for processing')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Initialize calculator
    calculator = CLIPSoftBiasCalculator(device=args.device)
    
    # Run comparison
    try:
        results = calculator.compare_models(
            teacher_model_path=args.teacher_model,
            student_model_path=args.student_model,
            dataset_path=args.dataset,
            class_names=args.classes,
            model_name=args.model_name,
            pretrained=args.pretrained,
            max_samples=args.max_samples,
            batch_size=args.batch_size
        )
        
        # Save results
        calculator.save_results_to_excel(results, args.output)
        
        # Print summary
        print("\n=== Results Summary ===")
        if 'teacher' in results and 'soft_bias' in results['teacher']:
            print("Teacher Model Soft Bias:")
            for class_name, bias in results['teacher']['soft_bias'].items():
                print(f"  {class_name}: {bias:.4f}")
        
        if 'student' in results and 'soft_bias' in results['student']:
            print("\nStudent Model Soft Bias:")
            for class_name, bias in results['student']['soft_bias'].items():
                print(f"  {class_name}: {bias:.4f}")
        
        if 'bias_differences' in results:
            print("\nBias Differences (Teacher - Student):")
            for class_name, diff in results['bias_differences'].items():
                print(f"  {class_name}: {diff:.4f}")
        
        print(f"\nResults saved to: {args.output}")
        
    except Exception as e:
        logger.error(f"Error in main execution: {e}")
        raise


if __name__ == "__main__":
    main()
