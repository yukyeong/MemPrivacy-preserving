"""
Example script for running CLIP soft bias calculation.

This script demonstrates how to use the CLIPSoftBiasCalculator to compare
teacher and student models on a given dataset.
"""

import os
import sys
from pathlib import Path

# Add the script directory to the path
script_dir = Path(__file__).parent
sys.path.append(str(script_dir))

from clip_soft_bias import CLIPSoftBiasCalculator

def main():
    """
    Example usage of CLIPSoftBiasCalculator.
    """
    # Configuration
    teacher_model_path = "[path/to/MemPrivacy-preserving/]pretrained_models/ViT_B_16_cc3m_12m_ep32.pt"
    student_model_path = "[path/to/MemPrivacy-preserving/]pretrained_models/ViT_T_cc3m_12m_ep32.pt"
    dataset_path = "[path/to/MemPrivacy-preserving/]datasets/Imagenet-1k"
    output_path = "[path/to/MemPrivacy-preserving/]results/clip_soft_bias_comparison.xlsx"
    
    # Custom class names (10 classes)
    class_names = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck"
    ]
    
    print("=== CLIP Soft Bias Calculator Example ===")
    print(f"Teacher Model: {teacher_model_path}")
    print(f"Student Model: {student_model_path}")
    print(f"Dataset: {dataset_path}")
    print(f"Output: {output_path}")
    print(f"Classes: {class_names}")
    print()
    
    # Check if files exist
    if not os.path.exists(teacher_model_path):
        print(f"Warning: Teacher model not found at {teacher_model_path}")
        print("Using pretrained model instead...")
        teacher_model_path = None
    
    if not os.path.exists(student_model_path):
        print(f"Warning: Student model not found at {student_model_path}")
        print("Using pretrained model instead...")
        student_model_path = None
    
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}")
        return
    
    # Initialize calculator
    calculator = CLIPSoftBiasCalculator()
    
    try:
        # Run comparison
        print("Starting model comparison...")
        results = calculator.compare_models(
            teacher_model_path=teacher_model_path,
            student_model_path=student_model_path,
            dataset_path=dataset_path,
            class_names=class_names,
            model_name="ViT-B-32",
            pretrained="laion2b_s34b_b79k",
            max_samples=500,  # Limit for example
            batch_size=16     # Smaller batch for example
        )
        
        # Save results
        print("Saving results to Excel...")
        calculator.save_results_to_excel(results, output_path)
        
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
        
        print(f"\nResults saved to: {output_path}")
        print("Example completed successfully!")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
