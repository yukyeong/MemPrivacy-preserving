"""
Example script demonstrating how to use the MIA data preprocessing module.

This script shows how to use the MIADataProcessor for various MIA attack scenarios.
"""

import os
import sys
import logging
from pathlib import Path

# Import directly from the same directory
from mia_data_preprocessing import MIADataProcessor, TextPreprocessor, OverlapDetector

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def example_basic_usage():
    """Example of basic MIA data preprocessing usage."""
    logger.info("=== Basic MIA Data Preprocessing Example ===")
    
    # Initialize the processor
    processor = MIADataProcessor(
        model_name="ViT-B-32",
        pretrained="laion2b_s34b_b79k",
        similarity_threshold=0.8
    )
    
    # Example data paths (adjust according to your actual data)
    datasets_dir = "[path/to/MemPrivacy-preserving/]datasets"
    
    # Check available datasets
    available_datasets = []
    if os.path.exists(datasets_dir):
        for item in os.listdir(datasets_dir):
            item_path = os.path.join(datasets_dir, item)
            if os.path.isfile(item_path) and (item.endswith('.csv') or item.endswith('.tsv')):
                available_datasets.append(item_path)
    
    logger.info(f"Found {len(available_datasets)} CSV/TSV datasets:")
    for dataset in available_datasets:
        logger.info(f"  - {dataset}")
    
    if not available_datasets:
        logger.warning("No CSV/TSV datasets found. Please check your datasets directory.")
        return
    
    # Use the first available dataset as an example
    example_dataset = available_datasets[0]
    logger.info(f"Using dataset: {example_dataset}")
    
    try:
        # Load dataset
        data = processor.load_dataset(example_dataset, dataset_type="auto")
        
        if data:
            logger.info(f"Successfully loaded dataset with {len(data.get('texts', []))} samples")
            
            # Show sample data
            if data.get('texts'):
                logger.info(f"Sample text: {data['texts'][0][:100]}...")
            if data.get('images'):
                logger.info(f"Sample image path: {data['images'][0]}")
        else:
            logger.warning("Failed to load dataset")
            
    except Exception as e:
        logger.error(f"Error in basic usage example: {e}")


def example_text_preprocessing():
    """Example of text preprocessing functionality."""
    logger.info("=== Text Preprocessing Example ===")
    
    # Initialize text preprocessor
    preprocessor = TextPreprocessor()
    
    # Example texts
    sample_texts = [
        "A beautiful sunset over the mountains with vibrant colors!",
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning and artificial intelligence are transforming the world."
    ]
    
    for i, text in enumerate(sample_texts):
        logger.info(f"Original text {i+1}: {text}")
        
        # Apply full preprocessing
        processed = preprocessor.preprocess(text)
        logger.info(f"Processed text {i+1}: {processed}")
        
        # Apply specific preprocessing steps
        steps = ['remove_whitespace', 'lowering', 'remove_punctuation']
        partial_processed = preprocessor.preprocess(text, steps=steps)
        logger.info(f"Partially processed text {i+1}: {partial_processed}")
        logger.info("---")


def example_overlap_detection():
    """Example of overlap detection functionality."""
    logger.info("=== Overlap Detection Example ===")
    
    # Initialize overlap detector
    detector = OverlapDetector(similarity_threshold=0.7)
    
    # Example candidate texts
    candidate_texts = [
        "A cat sitting on a windowsill",
        "Beautiful mountain landscape at sunset",
        "A dog playing in the park",
        "Urban cityscape with tall buildings"
    ]
    
    # Example reference texts (simulating a common set)
    reference_texts = np.array([
        "A cat sitting on a windowsill",  # Exact match
        "Mountain view during sunset",     # Similar
        "A bird flying in the sky",        # Different
        "City buildings and architecture"  # Similar
    ])
    
    # Detect text overlaps
    overlap_indices = detector.detect_text_overlap(candidate_texts, reference_texts)
    
    logger.info(f"Candidate texts: {candidate_texts}")
    logger.info(f"Reference texts: {reference_texts.tolist()}")
    logger.info(f"Overlap indices: {overlap_indices}")
    
    for idx in overlap_indices:
        logger.info(f"Overlap found: '{candidate_texts[idx]}' matches reference")


def example_feature_extraction():
    """Example of feature extraction (requires CLIP model)."""
    logger.info("=== Feature Extraction Example ===")
    
    try:
        # Initialize processor with CLIP model
        processor = MIADataProcessor()
        
        if processor.feature_engineer.model is None:
            logger.warning("CLIP model not available. Skipping feature extraction example.")
            return
        
        # Example data (you would load real images and texts)
        sample_texts = [
            "A beautiful landscape",
            "A cat sitting on a chair"
        ]
        
        # For demonstration, we'll just show the structure
        logger.info("Feature extraction would process:")
        logger.info(f"  - {len(sample_texts)} text samples")
        logger.info("  - Corresponding images")
        logger.info("  - Extract CLIP embeddings")
        logger.info("  - Calculate cosine similarities")
        
        logger.info("Feature extraction example completed (simulated)")
        
    except Exception as e:
        logger.error(f"Error in feature extraction example: {e}")


def example_full_pipeline():
    """Example of the full MIA data processing pipeline."""
    logger.info("=== Full MIA Pipeline Example ===")
    
    # This would be the complete pipeline for MIA attack preparation
    logger.info("Full pipeline would include:")
    logger.info("1. Load training and test datasets")
    logger.info("2. Load precomputed common sets")
    logger.info("3. Detect overlaps between datasets")
    logger.info("4. Select non-member samples")
    logger.info("5. Extract CLIP features")
    logger.info("6. Identify boundary samples")
    logger.info("7. Save processed data for attack models")
    
    # Example common set paths (these would be actual files in your setup)
    common_set_paths = {
        'CC3M_LAION_text': './CC3M_LAION_commonset.npy',
        'CC3M_LAION_url': './CC3M_LAION_url_commonset.npy',
        'CC12M_LAION_text': './CC12M_LAION_commonset.npy',
        'CC12M_LAION_url': './CC12M_LAION_url_commonset.npy'
    }
    
    logger.info("Common set paths configured:")
    for name, path in common_set_paths.items():
        exists = "✓" if os.path.exists(path) else "✗"
        logger.info(f"  {exists} {name}: {path}")


def main():
    """Run all examples."""
    logger.info("Starting MIA Data Preprocessing Examples")
    logger.info("=" * 50)
    
    try:
        example_basic_usage()
        print()
        
        example_text_preprocessing()
        print()
        
        example_overlap_detection()
        print()
        
        example_feature_extraction()
        print()
        
        example_full_pipeline()
        
        logger.info("=" * 50)
        logger.info("All examples completed successfully!")
        
    except Exception as e:
        logger.error(f"Error running examples: {e}")


if __name__ == "__main__":
    import numpy as np
    main()
