"""
Extract Soft Bias from training log and save to Excel.

This script extracts Soft Bias values from training log files and saves them to Excel format.
"""

import re
import json
import os
import sys
import argparse
from pathlib import Path
from typing import Dict, Optional
from datetime import datetime

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False
    try:
        from openpyxl import Workbook
        HAS_OPENPYXL = True
    except ImportError:
        HAS_OPENPYXL = False

# Configure logging
import logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def extract_soft_bias_from_log(log_file_path: str, model_type: str = "student") -> Optional[Dict[str, float]]:
    """
    Extract Soft Bias values from training log file.
    
    Args:
        log_file_path: Path to training log file
        model_type: Type of model ('student' or 'teacher')
        
    Returns:
        Dictionary with Soft Bias values for each class, or None if not found
    """
    if not os.path.exists(log_file_path):
        logger.error(f"Log file not found: {log_file_path}")
        return None
    
    logger.info(f"Reading log file: {log_file_path}")
    
    # Pattern to match Soft Bias output
    # Format: "Student Soft Bias computed at epoch X: {'airplane': 0.096, ...}"
    # or "Teacher Soft Bias computed at epoch X: {'airplane': 0.0999, ...}"
    pattern = rf"{model_type.capitalize()} Soft Bias computed at epoch \d+: ({{.*?}})"
    
    soft_bias_dict = None
    
    try:
        with open(log_file_path, 'r', encoding='utf-8') as f:
            for line in f:
                match = re.search(pattern, line)
                if match:
                    # Extract the dictionary string
                    dict_str = match.group(1)
                    try:
                        # Convert string representation to actual dictionary
                        # Replace single quotes with double quotes for JSON parsing
                        dict_str = dict_str.replace("'", '"')
                        soft_bias_dict = json.loads(dict_str)
                        logger.info(f"Found {model_type} Soft Bias at: {line.strip()[:100]}...")
                        break
                    except json.JSONDecodeError as e:
                        logger.warning(f"Failed to parse Soft Bias dictionary: {e}")
                        # Try alternative parsing method
                        try:
                            # Use eval as fallback (safe here since we control the input)
                            dict_str = match.group(1)
                            soft_bias_dict = eval(dict_str)
                            logger.info(f"Parsed Soft Bias using eval fallback")
                            break
                        except Exception as e2:
                            logger.warning(f"Failed to parse with eval: {e2}")
                            continue
        
        if soft_bias_dict is None:
            logger.warning(f"No {model_type} Soft Bias found in log file")
            # Try alternative pattern: "Soft Bias: {'airplane': 0.096, ...}"
            with open(log_file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if "Soft Bias:" in line and model_type.lower() in line.lower():
                        match = re.search(r"Soft Bias: ({{.*?}})", line)
                        if match:
                            dict_str = match.group(1)
                            try:
                                dict_str = dict_str.replace("'", '"')
                                soft_bias_dict = json.loads(dict_str)
                                logger.info(f"Found Soft Bias using alternative pattern")
                                break
                            except:
                                try:
                                    soft_bias_dict = eval(dict_str)
                                    break
                                except:
                                    continue
        
        return soft_bias_dict
        
    except Exception as e:
        logger.error(f"Error reading log file: {e}")
        return None


def save_soft_bias_to_excel(soft_bias_dict: Dict[str, float], 
                            output_path: str,
                            model_name: str = "Efficientnet_b0",
                            experiment_name: str = "Efficientnet_b0_imagenet_rn101_kd"):
    """
    Save Soft Bias values to Excel file.
    
    Args:
        soft_bias_dict: Dictionary with Soft Bias values
        output_path: Output Excel file path
        model_name: Name of the model
        experiment_name: Name of the experiment
    """
    try:
        # Ensure output directory exists
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)
        
        if HAS_PANDAS:
            # Use pandas if available
            # Create DataFrame
            data = {
                'Class': list(soft_bias_dict.keys()),
                'Soft_Bias': list(soft_bias_dict.values())
            }
            df = pd.DataFrame(data)
            
            # Add metadata columns
            df['Model'] = model_name
            df['Experiment'] = experiment_name
            df['Timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
            # Reorder columns
            df = df[['Model', 'Experiment', 'Class', 'Soft_Bias', 'Timestamp']]
            
            # Save to Excel
            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                df.to_excel(writer, sheet_name='Soft_Bias', index=False)
                
                # Create summary sheet
                summary_data = {
                    'Metric': [
                        'Model Name',
                        'Experiment Name',
                        'Number of Classes',
                        'Total Soft Bias Sum',
                        'Average Soft Bias',
                        'Min Soft Bias',
                        'Max Soft Bias',
                        'Timestamp'
                    ],
                    'Value': [
                        model_name,
                        experiment_name,
                        len(soft_bias_dict),
                        round(sum(soft_bias_dict.values()), 4),
                        round(sum(soft_bias_dict.values()) / len(soft_bias_dict), 4),
                        round(min(soft_bias_dict.values()), 4),
                        round(max(soft_bias_dict.values()), 4),
                        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    ]
                }
                summary_df = pd.DataFrame(summary_data)
                summary_df.to_excel(writer, sheet_name='Summary', index=False)
        elif HAS_OPENPYXL:
            # Use openpyxl directly if pandas not available
            wb = Workbook()
            
            # Soft Bias sheet
            ws1 = wb.active
            ws1.title = "Soft_Bias"
            ws1.append(['Model', 'Experiment', 'Class', 'Soft_Bias', 'Timestamp'])
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            for class_name, bias in soft_bias_dict.items():
                ws1.append([model_name, experiment_name, class_name, bias, timestamp])
            
            # Summary sheet
            ws2 = wb.create_sheet("Summary")
            ws2.append(['Metric', 'Value'])
            ws2.append(['Model Name', model_name])
            ws2.append(['Experiment Name', experiment_name])
            ws2.append(['Number of Classes', len(soft_bias_dict)])
            ws2.append(['Total Soft Bias Sum', round(sum(soft_bias_dict.values()), 4)])
            ws2.append(['Average Soft Bias', round(sum(soft_bias_dict.values()) / len(soft_bias_dict), 4)])
            ws2.append(['Min Soft Bias', round(min(soft_bias_dict.values()), 4)])
            ws2.append(['Max Soft Bias', round(max(soft_bias_dict.values()), 4)])
            ws2.append(['Timestamp', timestamp])
            
            wb.save(output_path)
        else:
            # Fallback: save as JSON
            json_path = output_path.replace('.xlsx', '.json')
            results = {
                'model_name': model_name,
                'experiment_name': experiment_name,
                'soft_bias': soft_bias_dict,
                'summary': {
                    'number_of_classes': len(soft_bias_dict),
                    'total_sum': round(sum(soft_bias_dict.values()), 4),
                    'average': round(sum(soft_bias_dict.values()) / len(soft_bias_dict), 4),
                    'min': round(min(soft_bias_dict.values()), 4),
                    'max': round(max(soft_bias_dict.values()), 4)
                },
                'timestamp': datetime.now().isoformat()
            }
            with open(json_path, 'w') as f:
                json.dump(results, f, indent=2)
            logger.warning(f"pandas and openpyxl not available. Saved to JSON instead: {json_path}")
            output_path = json_path
        
        logger.info(f"Soft Bias saved to: {output_path}")
        
        # Print summary
        print("\n=== Soft Bias Summary ===")
        print(f"Model: {model_name}")
        print(f"Experiment: {experiment_name}")
        print(f"Number of Classes: {len(soft_bias_dict)}")
        print("\nSoft Bias by Class:")
        for class_name, bias in soft_bias_dict.items():
            print(f"  {class_name}: {bias:.4f}")
        print(f"\nAverage Soft Bias: {sum(soft_bias_dict.values()) / len(soft_bias_dict):.4f}")
        print(f"Total Sum: {sum(soft_bias_dict.values()):.4f}")
        print(f"\nResults saved to: {output_path}")
        
    except Exception as e:
        logger.error(f"Error saving to Excel: {e}")
        raise


def main():
    """
    Main function for command-line usage.
    """
    parser = argparse.ArgumentParser(description='Extract Soft Bias from training log and save to Excel')
    parser.add_argument('--log-file', type=str, required=True,
                       help='Path to training log file')
    parser.add_argument('--output', type=str, required=True,
                       help='Output Excel file path')
    parser.add_argument('--model-name', type=str, default='Efficientnet_b0',
                       help='Name of the model')
    parser.add_argument('--experiment-name', type=str, default='Efficientnet_b0_imagenet_rn101_kd',
                       help='Name of the experiment')
    parser.add_argument('--model-type', type=str, default='student',
                       choices=['student', 'teacher'],
                       help='Type of model (student or teacher)')
    
    args = parser.parse_args()
    
    # Extract Soft Bias from log
    soft_bias = extract_soft_bias_from_log(args.log_file, args.model_type)
    
    if soft_bias is None:
        logger.error("Failed to extract Soft Bias from log file")
        sys.exit(1)
    
    # Save to Excel
    save_soft_bias_to_excel(
        soft_bias,
        args.output,
        args.model_name,
        args.experiment_name
    )


if __name__ == "__main__":
    main()

