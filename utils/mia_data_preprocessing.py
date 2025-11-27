"""
MIA Data Preprocessing Module for Membership Inference Attack Defense

This module provides comprehensive data preprocessing functionality for membership inference attacks
on multimodal contrastive learning models, specifically CLIP-based models. It includes overlap detection,
non-member selection, pseudo-member identification, and feature engineering capabilities.

Author: MemPrivacy-preserving Team
Date: 2024
"""

import ast
import json
import logging
import math
import os
import random
import sys
import time
import string
import re
from dataclasses import dataclass
from multiprocessing import Value
from typing import Dict, List, Tuple, Optional, Union, Any
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem.porter import PorterStemmer

# Optional imports with fallbacks
try:
    import braceexpand
except ImportError:
    braceexpand = None

try:
    import torchvision.datasets as datasets
except ImportError:
    datasets = None

try:
    import webdataset as wds
    from webdataset.filters import _shuffle
    from webdataset.tariterators import base_plus_ext, url_opener, tar_file_expander, valid_sample
except ImportError:
    wds = None
    _shuffle = None
    base_plus_ext = None
    url_opener = None
    tar_file_expander = None
    valid_sample = None

try:
    from torch.utils.data import SubsetRandomSampler, IterableDataset, get_worker_info
    from torch.utils.data.distributed import DistributedSampler
except ImportError:
    SubsetRandomSampler = None
    IterableDataset = None
    get_worker_info = None
    DistributedSampler = None

try:
    import horovod.torch as hvd
except ImportError:
    hvd = None

try:
    import open_clip
    from open_clip import tokenizer, tokenize
except ImportError:
    open_clip = None
    tokenizer = None
    tokenize = None

# Download required NLTK data
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
except:
    pass

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextPreprocessor:
    """
    Text preprocessing utilities for MIA data processing.
    
    Provides comprehensive text cleaning and normalization functions
    for consistent text processing across different datasets.
    """
    
    def __init__(self, language: str = 'english'):
        """
        Initialize text preprocessor.
        
        Args:
            language: Language for stopwords removal
        """
        self.language = language
        self.stemmer = PorterStemmer()
        try:
            self.stopwords = set(stopwords.words(language))
        except:
            self.stopwords = set()
    
    def remove_whitespace(self, text: str) -> str:
        """Remove leading and trailing whitespace."""
        return text.strip()
    
    def lowering(self, text: str) -> str:
        """Convert text to lowercase."""
        return text.lower()
    
    def remove_numbers(self, text: str) -> str:
        """Remove numeric characters from text."""
        return re.sub(r'\d+', '', text)
    
    def remove_punctuation(self, text: str) -> str:
        """Remove punctuation from text."""
        return "".join([i for i in text if i not in string.punctuation])
    
    def remove_stopwords(self, text: str) -> str:
        """Remove stopwords from text."""
        try:
            tokens = word_tokenize(text)
            tokens_wo_stopwords = [t for t in tokens if t not in self.stopwords]
            return " ".join(tokens_wo_stopwords)
        except:
            return text
    
    def stem_words(self, text: str) -> str:
        """Apply stemming to words in text."""
        try:
            word_tokens = word_tokenize(text)
            stems = [self.stemmer.stem(word) for word in word_tokens]
            return " ".join(stems)
        except:
            return text
    
    def preprocess(self, text: str, steps: List[str] = None) -> str:
        """
        Apply text preprocessing pipeline.
        
        Args:
            text: Input text to preprocess
            steps: List of preprocessing steps to apply
            
        Returns:
            Preprocessed text
        """
        if steps is None:
            steps = ['remove_whitespace', 'lowering', 'remove_numbers', 
                    'remove_punctuation', 'remove_stopwords']
        
        processed_text = text
        for step in steps:
            if hasattr(self, step):
                processed_text = getattr(self, step)(processed_text)
        
        return processed_text


class OverlapDetector:
    """
    Overlap detection utilities for identifying duplicate or similar samples
    between training and test sets using various similarity metrics.
    """
    
    def __init__(self, similarity_threshold: float = 0.8):
        """
        Initialize overlap detector.
        
        Args:
            similarity_threshold: Threshold for considering samples as similar
        """
        self.similarity_threshold = similarity_threshold
        self.text_preprocessor = TextPreprocessor()
    
    def load_common_sets(self, common_set_paths: Dict[str, str]) -> Dict[str, np.ndarray]:
        """
        Load precomputed common sets for overlap detection.
        
        Args:
            common_set_paths: Dictionary mapping dataset names to file paths
            
        Returns:
            Dictionary containing loaded common sets
        """
        common_sets = {}
        for name, path in common_set_paths.items():
            try:
                if os.path.exists(path):
                    common_sets[name] = np.load(path)
                    logger.info(f"Loaded common set {name} with {len(common_sets[name])} items")
                else:
                    logger.warning(f"Common set file not found: {path}")
            except Exception as e:
                logger.error(f"Error loading common set {name}: {e}")
        
        return common_sets
    
    def detect_text_overlap(self, 
                          candidate_texts: List[str], 
                          reference_texts: np.ndarray,
                          preprocess: bool = True) -> np.ndarray:
        """
        Detect text overlap between candidate and reference texts.
        
        Args:
            candidate_texts: List of candidate text samples
            reference_texts: Reference text samples for comparison
            preprocess: Whether to preprocess texts before comparison
            
        Returns:
            Boolean array indicating which candidates have overlaps
        """
        if preprocess:
            candidate_texts = [self.text_preprocessor.preprocess(text) for text in candidate_texts]
            reference_texts = np.array([self.text_preprocessor.preprocess(text) for text in reference_texts])
        
        # Find exact matches
        candidate_array = np.array(candidate_texts)
        common = np.intersect1d(candidate_array, reference_texts)
        overlap_indices = np.where(np.isin(candidate_array, common))[0]
        
        return overlap_indices
    
    def detect_url_overlap(self, 
                          candidate_urls: List[str], 
                          reference_urls: np.ndarray) -> np.ndarray:
        """
        Detect URL overlap between candidate and reference URLs.
        
        Args:
            candidate_urls: List of candidate URLs
            reference_urls: Reference URLs for comparison
            
        Returns:
            Boolean array indicating which candidates have URL overlaps
        """
        candidate_array = np.array(candidate_urls)
        common = np.intersect1d(candidate_array, reference_urls)
        overlap_indices = np.where(np.isin(candidate_array, common))[0]
        
        return overlap_indices
    
    def detect_semantic_similarity(self, 
                                 candidate_texts: List[str],
                                 reference_texts: List[str],
                                 method: str = 'tfidf') -> np.ndarray:
        """
        Detect semantic similarity between texts using various methods.
        
        Args:
            candidate_texts: List of candidate texts
            reference_texts: List of reference texts
            method: Similarity method ('tfidf', 'cosine')
            
        Returns:
            Boolean array indicating similar texts
        """
        if method == 'tfidf':
            # Preprocess texts
            processed_candidates = [self.text_preprocessor.preprocess(text) for text in candidate_texts]
            processed_references = [self.text_preprocessor.preprocess(text) for text in reference_texts]
            
            # Create TF-IDF vectors
            vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
            all_texts = processed_candidates + processed_references
            tfidf_matrix = vectorizer.fit_transform(all_texts)
            
            # Calculate cosine similarity
            candidate_vectors = tfidf_matrix[:len(processed_candidates)]
            reference_vectors = tfidf_matrix[len(processed_candidates):]
            
            similarity_matrix = cosine_similarity(candidate_vectors, reference_vectors)
            
            # Find similar texts
            max_similarities = np.max(similarity_matrix, axis=1)
            similar_indices = np.where(max_similarities >= self.similarity_threshold)[0]
            
            return similar_indices
        
        else:
            raise ValueError(f"Unsupported similarity method: {method}")


class NonMemberSelector:
    """
    Non-member selection utilities for identifying samples that are definitely
    not members of the training set.
    """
    
    def __init__(self, overlap_detector: OverlapDetector):
        """
        Initialize non-member selector.
        
        Args:
            overlap_detector: OverlapDetector instance for overlap detection
        """
        self.overlap_detector = overlap_detector
    
    def select_non_members(self, 
                          candidate_data: Dict[str, Any],
                          common_sets: Dict[str, np.ndarray],
                          selection_ratio: float = 0.05,
                          overlap_threshold: float = 0.0) -> Dict[str, Any]:
        """
        Select non-member samples from candidate data.
        
        Args:
            candidate_data: Dictionary containing candidate samples
            common_sets: Precomputed common sets for overlap detection
            selection_ratio: Ratio of samples to select
            overlap_threshold: Maximum allowed overlap ratio
            
        Returns:
            Dictionary containing selected non-member samples
        """
        texts = candidate_data.get('texts', [])
        urls = candidate_data.get('urls', [])
        images = candidate_data.get('images', [])
        
        if not texts:
            logger.warning("No texts found in candidate data")
            return {}
        
        # Detect overlaps
        text_overlaps = set()
        url_overlaps = set()
        
        for name, common_set in common_sets.items():
            if 'text' in name.lower():
                overlaps = self.overlap_detector.detect_text_overlap(texts, common_set)
                text_overlaps.update(overlaps)
            elif 'url' in name.lower():
                overlaps = self.overlap_detector.detect_url_overlap(urls, common_set)
                url_overlaps.update(overlaps)
        
        # Combine all overlaps
        all_overlaps = text_overlaps.union(url_overlaps)
        
        # Random sampling
        total_samples = len(texts)
        sample_size = int(total_samples * selection_ratio)
        all_indices = set(range(total_samples))
        
        # Remove overlapping samples
        non_overlap_indices = all_indices - all_overlaps
        
        if len(non_overlap_indices) < sample_size:
            logger.warning(f"Not enough non-overlapping samples. Found {len(non_overlap_indices)}, need {sample_size}")
            sample_size = len(non_overlap_indices)
        
        # Random selection from non-overlapping samples
        selected_indices = np.random.choice(
            list(non_overlap_indices), 
            size=sample_size, 
            replace=False
        )
        
        # Create result dictionary
        result = {
            'texts': [texts[i] for i in selected_indices],
            'urls': [urls[i] for i in selected_indices] if urls else [],
            'images': [images[i] for i in selected_indices] if images else [],
            'indices': selected_indices,
            'overlap_count': len(all_overlaps),
            'total_candidates': total_samples
        }
        
        logger.info(f"Selected {len(selected_indices)} non-member samples from {total_samples} candidates")
        logger.info(f"Found {len(all_overlaps)} overlapping samples")
        
        return result


class PseudoMemberIdentifier:
    """
    Pseudo-member identification utilities for finding boundary samples
    that might be misclassified by the attack model.
    """
    
    def __init__(self, confidence_threshold: float = 0.5):
        """
        Initialize pseudo-member identifier.
        
        Args:
            confidence_threshold: Threshold for identifying boundary samples
        """
        self.confidence_threshold = confidence_threshold
    
    def identify_boundary_samples(self, 
                                features: torch.Tensor,
                                labels: torch.Tensor,
                                model: nn.Module,
                                device: torch.device) -> Dict[str, Any]:
        """
        Identify boundary samples based on model confidence.
        
        Args:
            features: Input features
            labels: Ground truth labels
            model: Trained model for prediction
            device: Device for computation
            
        Returns:
            Dictionary containing boundary sample information
        """
        model.eval()
        boundary_samples = []
        high_confidence_samples = []
        
        with torch.no_grad():
            features = features.to(device)
            outputs = model(features)
            
            if hasattr(outputs, 'logits'):
                predictions = torch.softmax(outputs.logits, dim=1)
            else:
                predictions = torch.softmax(outputs, dim=1)
            
            max_confidences = torch.max(predictions, dim=1)[0]
            
            for i, (confidence, label, pred) in enumerate(zip(max_confidences, labels, predictions)):
                if confidence < self.confidence_threshold:
                    boundary_samples.append({
                        'index': i,
                        'confidence': confidence.item(),
                        'true_label': label.item(),
                        'predicted_label': torch.argmax(pred).item(),
                        'features': features[i].cpu()
                    })
                else:
                    high_confidence_samples.append({
                        'index': i,
                        'confidence': confidence.item(),
                        'true_label': label.item(),
                        'predicted_label': torch.argmax(pred).item(),
                        'features': features[i].cpu()
                    })
        
        return {
            'boundary_samples': boundary_samples,
            'high_confidence_samples': high_confidence_samples,
            'boundary_ratio': len(boundary_samples) / len(features)
        }


class FeatureEngineer:
    """
    Feature engineering utilities for extracting CLIP embeddings and
    other multimodal features for MIA attack models.
    """
    
    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k"):
        """
        Initialize feature engineer.
        
        Args:
            model_name: CLIP model name
            pretrained: Pretrained model variant
        """
        self.model_name = model_name
        self.pretrained = pretrained
        self.model = None
        self.preprocess = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        if open_clip is not None:
            self._load_model()
    
    def _load_model(self):
        """Load CLIP model for feature extraction."""
        try:
            self.model, _, self.preprocess = open_clip.create_model_and_transforms(
                self.model_name, 
                pretrained=self.pretrained
            )
            self.model = self.model.to(self.device)
            self.model.eval()
            logger.info(f"Loaded CLIP model: {self.model_name} with {self.pretrained}")
        except Exception as e:
            logger.error(f"Error loading CLIP model: {e}")
            self.model = None
    
    def extract_clip_features(self, 
                            images: List[Image.Image], 
                            texts: List[str],
                            batch_size: int = 32) -> Dict[str, torch.Tensor]:
        """
        Extract CLIP features for images and texts.
        
        Args:
            images: List of PIL Images
            texts: List of text captions
            batch_size: Batch size for processing
            
        Returns:
            Dictionary containing extracted features
        """
        if self.model is None:
            raise RuntimeError("CLIP model not loaded")
        
        image_features = []
        text_features = []
        cosine_similarities = []
        
        # Process in batches
        for i in range(0, len(images), batch_size):
            batch_images = images[i:i+batch_size]
            batch_texts = texts[i:i+batch_size]
            
            # Preprocess images
            processed_images = torch.stack([
                self.preprocess(img) for img in batch_images
            ]).to(self.device)
            
            # Tokenize texts
            if tokenize is not None:
                tokenized_texts = tokenize(batch_texts).to(self.device)
            else:
                raise RuntimeError("OpenCLIP tokenize function not available")
            
            # Extract features
            with torch.no_grad(), torch.cuda.amp.autocast():
                image_feats, text_feats, logit_scale = self.model(processed_images, tokenized_texts)
            
            # Calculate cosine similarities
            cs = torch.diagonal(image_feats @ text_feats.T)
            
            image_features.append(image_feats.cpu())
            text_features.append(text_feats.cpu())
            cosine_similarities.append(cs.cpu())
        
        # Concatenate all features
        image_features = torch.cat(image_features, dim=0)
        text_features = torch.cat(text_features, dim=0)
        cosine_similarities = torch.cat(cosine_similarities, dim=0)
        
        # Create combined features
        combined_features = torch.cat([image_features, text_features], dim=1)
        
        return {
            'image_features': image_features,
            'text_features': text_features,
            'combined_features': combined_features,
            'cosine_similarities': cosine_similarities
        }


class MIADataProcessor:
    """
    Main MIA data processing class that orchestrates all preprocessing steps.
    """
    
    def __init__(self, 
                 model_name: str = "ViT-B-32",
                 pretrained: str = "laion2b_s34b_b79k",
                 similarity_threshold: float = 0.8,
                 confidence_threshold: float = 0.5):
        """
        Initialize MIA data processor.
        
        Args:
            model_name: CLIP model name for feature extraction
            pretrained: Pretrained model variant
            similarity_threshold: Threshold for overlap detection
            confidence_threshold: Threshold for pseudo-member identification
        """
        self.text_preprocessor = TextPreprocessor()
        self.overlap_detector = OverlapDetector(similarity_threshold)
        self.non_member_selector = NonMemberSelector(self.overlap_detector)
        self.pseudo_member_identifier = PseudoMemberIdentifier(confidence_threshold)
        self.feature_engineer = FeatureEngineer(model_name, pretrained)
        
        logger.info("MIA Data Processor initialized")
    
    def load_dataset(self, 
                    data_path: str,
                    dataset_type: str = "auto",
                    img_key: str = "image_path",
                    caption_key: str = "caption",
                    sep: str = "\t") -> Dict[str, Any]:
        """
        Load dataset from various formats.
        
        Args:
            data_path: Path to dataset
            dataset_type: Type of dataset ('csv', 'parquet', 'webdataset', 'auto')
            img_key: Key for image paths in CSV/parquet
            caption_key: Key for captions in CSV/parquet
            sep: Separator for CSV files
            
        Returns:
            Dictionary containing loaded dataset
        """
        if dataset_type == "auto":
            if data_path.endswith('.csv') or data_path.endswith('.tsv'):
                dataset_type = "csv"
            elif data_path.endswith('.parquet'):
                dataset_type = "parquet"
            elif data_path.endswith('.tar'):
                dataset_type = "webdataset"
            else:
                raise ValueError(f"Cannot determine dataset type for: {data_path}")
        
        if dataset_type == "csv":
            return self._load_csv_dataset(data_path, img_key, caption_key, sep)
        elif dataset_type == "parquet":
            return self._load_parquet_dataset(data_path, img_key, caption_key)
        elif dataset_type == "webdataset":
            return self._load_webdataset(data_path)
        else:
            raise ValueError(f"Unsupported dataset type: {dataset_type}")
    
    def _load_csv_dataset(self, 
                         data_path: str,
                         img_key: str,
                         caption_key: str,
                         sep: str) -> Dict[str, Any]:
        """Load CSV dataset."""
        try:
            df = pd.read_csv(data_path, sep=sep)
            logger.info(f"Loaded CSV dataset with {len(df)} samples")
            
            return {
                'images': df[img_key].tolist(),
                'texts': df[caption_key].tolist(),
                'urls': df.get('url', []).tolist() if 'url' in df.columns else [],
                'metadata': df.to_dict('records')
            }
        except Exception as e:
            logger.error(f"Error loading CSV dataset: {e}")
            return {}
    
    def _load_parquet_dataset(self, 
                             data_path: str,
                             img_key: str,
                             caption_key: str) -> Dict[str, Any]:
        """Load Parquet dataset."""
        try:
            df = pd.read_parquet(data_path)
            logger.info(f"Loaded Parquet dataset with {len(df)} samples")
            
            return {
                'images': df[img_key].tolist(),
                'texts': df[caption_key].tolist(),
                'urls': df.get('url', []).tolist() if 'url' in df.columns else [],
                'metadata': df.to_dict('records')
            }
        except Exception as e:
            logger.error(f"Error loading Parquet dataset: {e}")
            return {}
    
    def _load_webdataset(self, data_path: str) -> Dict[str, Any]:
        """Load WebDataset format."""
        # This would require more complex implementation
        # For now, return empty dict
        logger.warning("WebDataset loading not fully implemented")
        return {}
    
    def process_for_mia_attack(self, 
                              train_data: Dict[str, Any],
                              test_data: Dict[str, Any],
                              common_set_paths: Dict[str, str],
                              selection_ratio: float = 0.05) -> Dict[str, Any]:
        """
        Process data for MIA attack with overlap detection and non-member selection.
        
        Args:
            train_data: Training dataset
            test_data: Test dataset
            common_set_paths: Paths to precomputed common sets
            selection_ratio: Ratio for non-member selection
            
        Returns:
            Processed data ready for MIA attack
        """
        logger.info("Starting MIA data processing")
        
        # Load common sets
        common_sets = self.overlap_detector.load_common_sets(common_set_paths)
        
        # Select non-members from test data
        non_members = self.non_member_selector.select_non_members(
            test_data, common_sets, selection_ratio
        )
        
        # Extract features for selected samples
        if non_members and self.feature_engineer.model is not None:
            # Load images
            images = []
            for img_path in non_members['images']:
                try:
                    img = Image.open(img_path).convert('RGB')
                    images.append(img)
                except Exception as e:
                    logger.warning(f"Error loading image {img_path}: {e}")
                    continue
            
            if images:
                features = self.feature_engineer.extract_clip_features(
                    images, non_members['texts']
                )
                non_members['features'] = features
        
        # Process training data for comparison
        train_features = None
        if train_data and self.feature_engineer.model is not None:
            train_images = []
            for img_path in train_data['images'][:1000]:  # Limit for efficiency
                try:
                    img = Image.open(img_path).convert('RGB')
                    train_images.append(img)
                except Exception as e:
                    logger.warning(f"Error loading training image {img_path}: {e}")
                    continue
            
            if train_images:
                train_features = self.feature_engineer.extract_clip_features(
                    train_images, train_data['texts'][:1000]
                )
        
        result = {
            'non_members': non_members,
            'train_features': train_features,
            'common_sets_loaded': list(common_sets.keys()),
            'processing_stats': {
                'total_test_samples': len(test_data.get('texts', [])),
                'selected_non_members': len(non_members.get('texts', [])),
                'overlap_detected': non_members.get('overlap_count', 0)
            }
        }
        
        logger.info("MIA data processing completed")
        return result
    
    def save_processed_data(self, 
                           processed_data: Dict[str, Any],
                           output_path: str):
        """
        Save processed data to disk.
        
        Args:
            processed_data: Processed data dictionary
            output_path: Output file path
        """
        try:
            # Convert tensors to numpy arrays for serialization
            serializable_data = {}
            for key, value in processed_data.items():
                if isinstance(value, torch.Tensor):
                    serializable_data[key] = value.cpu().numpy()
                elif isinstance(value, dict):
                    serializable_data[key] = {}
                    for sub_key, sub_value in value.items():
                        if isinstance(sub_value, torch.Tensor):
                            serializable_data[key][sub_key] = sub_value.cpu().numpy()
                        else:
                            serializable_data[key][sub_key] = sub_value
                else:
                    serializable_data[key] = value
            
            # Save as numpy file
            np.save(output_path, serializable_data)
            logger.info(f"Processed data saved to {output_path}")
            
        except Exception as e:
            logger.error(f"Error saving processed data: {e}")


def main():
    """
    Example usage of MIA data preprocessing pipeline.
    """
    # Initialize processor
    processor = MIADataProcessor(
        model_name="ViT-B-32",
        pretrained="laion2b_s34b_b79k"
    )
    
    # Example data paths (adjust according to your setup)
    train_data_path = "[path/to/MemPrivacy-preserving/]datasets/cc3m_train.csv"
    test_data_path = "[path/to/MemPrivacy-preserving/]datasets/cc3m_val.tsv"
    
    # Common set paths (adjust according to your setup)
    common_set_paths = {
        'CC3M_LAION_text': './CC3M_LAION_commonset.npy',
        'CC3M_LAION_url': './CC3M_LAION_url_commonset.npy',
        'CC12M_LAION_text': './CC12M_LAION_commonset.npy',
        'CC12M_LAION_url': './CC12M_LAION_url_commonset.npy'
    }
    
    try:
        # Load datasets
        logger.info("Loading datasets...")
        train_data = processor.load_dataset(train_data_path, dataset_type="csv")
        test_data = processor.load_dataset(test_data_path, dataset_type="csv", sep="\t")
        
        # Process for MIA attack
        logger.info("Processing data for MIA attack...")
        processed_data = processor.process_for_mia_attack(
            train_data, test_data, common_set_paths
        )
        
        # Save processed data
        output_path = "[path/to/MemPrivacy-preserving/]results/mia_processed_data.npy"
        processor.save_processed_data(processed_data, output_path)
        
        logger.info("MIA data preprocessing completed successfully")
        
    except Exception as e:
        logger.error(f"Error in main processing pipeline: {e}")


if __name__ == "__main__":
    main()
