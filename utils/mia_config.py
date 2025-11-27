"""
Configuration file for MIA data preprocessing.

This file contains default configurations and paths for the MIA data preprocessing pipeline.
Users should modify these paths according to their specific setup.
"""

import os
from pathlib import Path
from typing import Dict, List, Optional

# Base paths
BASE_DIR = Path("/data/august/MemPrivacy-preserving")
DATASETS_DIR = BASE_DIR / "datasets"
RESULTS_DIR = BASE_DIR / "results"
PRETRAINED_MODELS_DIR = BASE_DIR / "pretrained_models"

# Dataset paths
DATASET_PATHS = {
    "cc3m_train": DATASETS_DIR / "cc3m_train.csv",
    "cc3m_val": DATASETS_DIR / "cc3m_val.tsv",
    "cc12m_val": DATASETS_DIR / "cc12m_val",
    "mscoco": DATASETS_DIR / "MSCOCO2017",
    "flickr30k": DATASETS_DIR / "Flickr30k",
    "imagenet": DATASETS_DIR / "Imagenet-1k",
}

# Common set paths (precomputed overlap detection files)
COMMON_SET_PATHS = {
    "CC3M_LAION_text": "./CC3M_LAION_commonset.npy",
    "CC3M_LAION_unique": "./CC3M_LAION_unqiue_commonset.npy", 
    "CC3M_LAION_url": "./CC3M_LAION_url_commonset.npy",
    "CC12M_LAION_text": "./CC12M_LAION_commonset.npy",
    "CC12M_LAION_unique": "./CC12M_LAION_unqiue_commonset.npy",
    "CC12M_LAION_url": "./CC12M_LAION_url_commonset.npy",
    "MSCOCO_LAION_text": "./MSCOCO_LAION_commonset.npy",
    "MSCOCO_LAION_unique": "./MSCOCO_LAION_unqiue_commonset.npy",
}

# CLIP model configurations
CLIP_MODELS = {
    "ViT-B-32": "laion2b_s34b_b79k",
    "ViT-B-16": "cc3m_12m_ep32", 
    "ViT-L-14": "laion2b_s32b_b82k",
    "RN50": "openai",
    "RN101": "openai",
    "RN50x4": "openai",
    "RN50x16": "openai",
    "RN50x64": "openai",
    "MobileViT-S": "cc3m_12m_ep32",
    "Mobilenetv3": "cc3m_12m_ep32",
    "EfficientNet-B0": "cc3m_12m_ep32",
    "Efficientnet_b0": "cc3m_12m_ep32",
    "Swin-T": "cc3m_12m_ep32",
}

# Default processing parameters
DEFAULT_PARAMS = {
    "similarity_threshold": 0.8,
    "confidence_threshold": 0.5,
    "selection_ratio": 0.05,
    "batch_size": 32,
    "max_samples": 10000,
    "overlap_threshold": 0.0,
}

# Text preprocessing options
TEXT_PREPROCESSING_STEPS = {
    "full": [
        "remove_whitespace",
        "lowering", 
        "remove_numbers",
        "remove_punctuation",
        "remove_stopwords"
    ],
    "basic": [
        "remove_whitespace",
        "lowering",
        "remove_punctuation"
    ],
    "minimal": [
        "remove_whitespace",
        "lowering"
    ]
}

# Dataset column mappings
DATASET_COLUMNS = {
    "cc3m": {
        "img_key": "image_path",
        "caption_key": "caption",
        "url_key": "url",
        "sep": "\t"
    },
    "cc12m": {
        "img_key": "image_path", 
        "caption_key": "caption",
        "url_key": "url",
        "sep": "\t"
    },
    "mscoco": {
        "img_key": "image_path",
        "caption_key": "caption", 
        "url_key": "url",
        "sep": ","
    },
    "flickr30k": {
        "img_key": "image_path",
        "caption_key": "caption",
        "url_key": "url", 
        "sep": "|"
    }
}

# Output file templates
OUTPUT_TEMPLATES = {
    "processed_data": "mia_processed_data_{dataset}_{timestamp}.npy",
    "features": "mia_features_{dataset}_{model}_{timestamp}.npy",
    "overlap_results": "overlap_detection_{dataset}_{timestamp}.json",
    "non_members": "non_members_{dataset}_{timestamp}.json",
    "boundary_samples": "boundary_samples_{dataset}_{timestamp}.json"
}

# Validation datasets for non-member selection
NON_TRAIN_DATASETS = {
    "cc3m_val": {
        "path": DATASETS_DIR / "cc3m_val",
        "num_samples": 10000,
        "common_sets": ["CC3M_LAION_text", "CC3M_LAION_url"]
    },
    "cc12m_val": {
        "path": DATASETS_DIR / "cc12m_val", 
        "num_samples": 10000,
        "common_sets": ["CC12M_LAION_text", "CC12M_LAION_url"]
    },
    "mscoco_val": {
        "path": DATASETS_DIR / "MSCOCO2017",
        "num_samples": 5000,
        "common_sets": ["MSCOCO_LAION_text"]
    }
}

# Feature extraction settings
FEATURE_EXTRACTION = {
    "image_size": (224, 224),
    "batch_size": 32,
    "num_workers": 4,
    "pin_memory": True,
    "normalize": True,
    "center_crop": True
}

# Logging configuration
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": RESULTS_DIR / "mia_preprocessing.log"
}

def get_dataset_config(dataset_name: str) -> Dict:
    """
    Get configuration for a specific dataset.
    
    Args:
        dataset_name: Name of the dataset
        
    Returns:
        Dictionary containing dataset configuration
    """
    if dataset_name not in DATASET_COLUMNS:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    config = DATASET_COLUMNS[dataset_name].copy()
    config["path"] = DATASET_PATHS.get(dataset_name)
    
    return config

def get_common_set_paths(dataset_name: str) -> Dict[str, str]:
    """
    Get common set paths for a specific dataset.
    
    Args:
        dataset_name: Name of the dataset
        
    Returns:
        Dictionary containing common set paths
    """
    if dataset_name == "cc3m":
        return {
            k: v for k, v in COMMON_SET_PATHS.items() 
            if "CC3M" in k
        }
    elif dataset_name == "cc12m":
        return {
            k: v for k, v in COMMON_SET_PATHS.items()
            if "CC12M" in k
        }
    elif dataset_name == "mscoco":
        return {
            k: v for k, v in COMMON_SET_PATHS.items()
            if "MSCOCO" in k
        }
    else:
        return COMMON_SET_PATHS

def validate_paths() -> Dict[str, bool]:
    """
    Validate that all configured paths exist.
    
    Returns:
        Dictionary indicating which paths exist
    """
    validation_results = {}
    
    # Check base directories
    validation_results["base_dir"] = BASE_DIR.exists()
    validation_results["datasets_dir"] = DATASETS_DIR.exists()
    validation_results["results_dir"] = RESULTS_DIR.exists()
    validation_results["pretrained_models_dir"] = PRETRAINED_MODELS_DIR.exists()
    
    # Check dataset paths
    for name, path in DATASET_PATHS.items():
        validation_results[f"dataset_{name}"] = path.exists()
    
    # Check common set paths
    for name, path in COMMON_SET_PATHS.items():
        validation_results[f"common_set_{name}"] = os.path.exists(path)
    
    return validation_results

def print_config_summary():
    """Print a summary of the current configuration."""
    print("=== MIA Data Preprocessing Configuration ===")
    print(f"Base Directory: {BASE_DIR}")
    print(f"Datasets Directory: {DATASETS_DIR}")
    print(f"Results Directory: {RESULTS_DIR}")
    print(f"Pretrained Models Directory: {PRETRAINED_MODELS_DIR}")
    print()
    
    print("Available Datasets:")
    for name, path in DATASET_PATHS.items():
        exists = "✓" if path.exists() else "✗"
        print(f"  {exists} {name}: {path}")
    print()
    
    print("Available CLIP Models:")
    for model, pretrained in CLIP_MODELS.items():
        print(f"  - {model}: {pretrained}")
    print()
    
    print("Common Set Files:")
    for name, path in COMMON_SET_PATHS.items():
        exists = "✓" if os.path.exists(path) else "✗"
        print(f"  {exists} {name}: {path}")
    print()
    
    print("Default Parameters:")
    for key, value in DEFAULT_PARAMS.items():
        print(f"  {key}: {value}")

if __name__ == "__main__":
    print_config_summary()
    
    print("\n=== Path Validation ===")
    validation = validate_paths()
    for path, exists in validation.items():
        status = "✓" if exists else "✗"
        print(f"{status} {path}")
