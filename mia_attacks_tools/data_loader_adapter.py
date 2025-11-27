"""
Data Loader Adapter for MSCOCO2017 and ImageNet-Sketch-Embed

This module provides adapters to load MSCOCO2017 (JSON format) and 
ImageNet-Sketch-Embed (parquet format) datasets in a format compatible 
with the mia_attacks attack pipeline.
"""

import os
import json
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from open_clip import tokenize
import logging
from tqdm import tqdm
import numpy as np
from collections import defaultdict

logger = logging.getLogger(__name__)


class MSCOCODataset(Dataset):
    """
    Dataset loader for MSCOCO2017 format.
    
    Expected structure:
    - Images directory: /path/to/train2017/
    - Captions file: /path/to/captions_train2017.json
    """
    
    def __init__(self, images_dir, captions_file, transform=None, max_samples=None):
        """
        Initialize MSCOCO dataset.
        
        Args:
            images_dir: Directory containing MSCOCO images
            captions_file: Path to captions JSON file
            transform: Image transformation function
            max_samples: Maximum number of samples to load (None for all)
        """
        self.images_dir = images_dir
        self.transform = transform
        
        print(f"Loading MSCOCO captions from {captions_file}...")
        # Load captions with progress indication
        with open(captions_file, 'r') as f:
            captions_data = json.load(f)
        
        print(f"Building image-caption mappings...")
        # Build image_id to captions mapping (more efficient using defaultdict)
        self.image_id_to_captions = defaultdict(list)
        annotations = captions_data.get('annotations', [])
        print(f"Processing {len(annotations)} annotations...")
        
        # Check if annotations have 'caption' field (captions_val2017.json) or need to use instances format
        has_caption_field = False
        if len(annotations) > 0:
            has_caption_field = 'caption' in annotations[0]
        
        if has_caption_field:
            # Standard captions file format (captions_val2017.json, captions_train2017.json)
            for ann in tqdm(annotations, desc="Processing annotations", leave=False):
                image_id = ann['image_id']
                caption = ann['caption']
                self.image_id_to_captions[image_id].append(caption)
        else:
            # instances_val2017.json format (for object detection, no caption field)
            # Try to find captions_val2017.json in the same directory
            captions_dir = os.path.dirname(captions_file)
            captions_val_file = os.path.join(captions_dir, 'captions_val2017.json')
            if os.path.exists(captions_val_file) and 'instances' in os.path.basename(captions_file):
                print(f"Warning: {os.path.basename(captions_file)} does not contain captions. Trying to load {os.path.basename(captions_val_file)} instead...")
                with open(captions_val_file, 'r') as f:
                    captions_val_data = json.load(f)
                annotations = captions_val_data.get('annotations', [])
                print(f"Processing {len(annotations)} annotations from captions_val2017.json...")
                for ann in tqdm(annotations, desc="Processing annotations", leave=False):
                    if 'caption' in ann:
                        image_id = ann['image_id']
                        caption = ann['caption']
                        self.image_id_to_captions[image_id].append(caption)
            else:
                raise ValueError(f"File {captions_file} does not contain caption annotations. "
                               f"Please use captions_val2017.json or captions_train2017.json instead of instances_val2017.json")
        
        # Build image_id to filename mapping (more efficient)
        self.image_id_to_filename = {}
        images = captions_data.get('images', [])
        print(f"Processing {len(images)} image entries...")
        for img in tqdm(images, desc="Processing images", leave=False):
            self.image_id_to_filename[img['id']] = img['file_name']
        
        # Create list of (image_id, filename, caption) pairs
        print(f"Creating sample list...")
        # Pre-list all files in directory for faster existence checking
        print(f"Pre-scanning image directory for faster lookup...")
        existing_files = set()
        if os.path.isdir(self.images_dir):
            # List all files in directory (one-time operation)
            for root, dirs, files in os.walk(self.images_dir):
                for file in files:
                    # Store both full path and relative path
                    full_path = os.path.join(root, file)
                    rel_path = os.path.relpath(full_path, self.images_dir)
                    existing_files.add(file)  # Just filename
                    existing_files.add(rel_path)  # Relative path
                    existing_files.add(os.path.basename(file))  # Basename
        
        print(f"Found {len(existing_files)} files in directory. Building sample list...")
        self.samples = []
        total_pairs = len(self.image_id_to_captions)
        for image_id, captions in tqdm(self.image_id_to_captions.items(), desc="Creating samples", total=total_pairs, leave=False):
            if image_id in self.image_id_to_filename:
                filename = self.image_id_to_filename[image_id]
                # Check if file exists using pre-scanned set (much faster)
                if filename in existing_files or os.path.basename(filename) in existing_files:
                    # Use the first caption for each image
                    image_path = os.path.join(self.images_dir, filename)
                    self.samples.append((image_id, filename, captions[0]))
                    if max_samples and len(self.samples) >= max_samples:
                        break
        
        logger.info(f"Loaded {len(self.samples)} image-caption pairs from MSCOCO")
        if max_samples and len(self.samples) < max_samples:
            logger.warning(f"Only {len(self.samples)} samples available, requested {max_samples}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        image_id, filename, caption = self.samples[idx]
        image_path = os.path.join(self.images_dir, filename)
        
        max_retries = 2  # Reduced retries for faster failure
        for retry in range(max_retries):
            try:
                # Load image (skip existence check since we already verified during init)
                image = Image.open(image_path).convert('RGB')
                if self.transform:
                    image = self.transform(image)
                
                # Return format compatible with webdataset: (image, text_string, metadata)
                # Note: text is returned as string, not tokenized, for compatibility with text_preprocessing
                # Use filename as identifier (not url) - directly from JSON file
                metadata = {
                    'image_id': image_id,  # Keep image_id for reference
                    'filename': filename,  # Use filename as primary identifier (from JSON file_name)
                    'caption': caption
                }
                
                return image, caption, metadata  # Return caption as string, not tokenized
            except (FileNotFoundError, OSError, IOError) as e:
                # File doesn't exist or can't be read, return dummy immediately
                if retry < max_retries - 1:
                    continue
                logger.debug(f"Error loading image {image_path}: {e}")
                dummy_image = Image.new('RGB', (224, 224), color=(128, 128, 128))
                if self.transform:
                    dummy_image = self.transform(dummy_image)
                metadata = {'image_id': image_id, 'filename': filename, 'caption': caption}
                return dummy_image, caption, metadata  # Return caption as string
            except Exception as e:
                # Other errors, try again
                if retry < max_retries - 1:
                    continue
                logger.debug(f"Unexpected error loading image {image_path}: {e}")
                dummy_image = Image.new('RGB', (224, 224), color=(128, 128, 128))
                if self.transform:
                    dummy_image = self.transform(dummy_image)
                metadata = {'image_id': image_id, 'filename': filename, 'caption': caption}
                return dummy_image, caption, metadata  # Return caption as string


class ImageNetSketchEmbedDataset(Dataset):
    """
    Dataset loader for ImageNet-Sketch-Embed parquet format.
    
    Expected structure:
    - Parquet file with columns: filepath, caption (or similar)
    """
    
    def __init__(self, parquet_file, transform=None, img_key='filepath', caption_key='caption', max_samples=None):
        """
        Initialize ImageNet-Sketch-Embed dataset.
        
        Args:
            parquet_file: Path to parquet file
            transform: Image transformation function
            img_key: Column name for image paths
            caption_key: Column name for captions
            max_samples: Maximum number of samples to load (None for all)
        """
        self.transform = transform
        self.img_key = img_key  # Will be updated if auto-detection finds alternative
        self.caption_key = caption_key
        
        print(f"Loading ImageNet-Sketch-Embed parquet file: {parquet_file}...")
        # Load parquet file with progress indication
        try:
            df = pd.read_parquet(parquet_file)
        except Exception as e:
            # Try with different engines
            try:
                df = pd.read_parquet(parquet_file, engine='pyarrow')
            except:
                try:
                    df = pd.read_parquet(parquet_file, engine='fastparquet')
                except:
                    raise RuntimeError(f"Failed to read parquet file with all engines: {e}")
        
        print(f"Parquet file loaded: {len(df)} rows, columns: {df.columns.tolist()}")
        
        # Check required columns - auto-detect image path column if not found
        if img_key not in df.columns:
            # Try common alternatives: image_path, filepath, path, image_file
            possible_img_keys = ['image_path', 'filepath', 'path', 'image_file', 'img_path']
            for alt_key in possible_img_keys:
                if alt_key in df.columns:
                    logger.warning(f"Column '{img_key}' not found, using '{alt_key}' instead")
                    self.img_key = alt_key
                    img_key = alt_key
                    break
            else:
                raise ValueError(f"Column '{img_key}' not found in parquet file. Available columns: {df.columns.tolist()}")
        else:
            self.img_key = img_key
        if caption_key not in df.columns:
            # Try to find a caption-like column
            possible_keys = [col for col in df.columns if 'caption' in col.lower() or 'text' in col.lower() or 'title' in col.lower()]
            if possible_keys:
                self.caption_key = possible_keys[0]
                logger.warning(f"Using '{self.caption_key}' as caption column")
            else:
                raise ValueError(f"Column '{caption_key}' not found in parquet file. Available columns: {df.columns.tolist()}")
        
        # Create samples list efficiently (using vectorized operations)
        print(f"Creating sample list from {len(df)} rows...")
        # Filter out rows with missing filepath or caption
        valid_mask = df[self.img_key].notna()
        if self.caption_key in df.columns:
            valid_mask = valid_mask & df[self.caption_key].notna()
        
        # Limit to max_samples if specified
        if max_samples:
            df = df[valid_mask].head(max_samples * 2)  # Load more to account for file existence check
        else:
            df = df[valid_mask]
        
        # Convert to list of tuples (more efficient than iterrows)
        filepaths = df[self.img_key].tolist()
        captions = df[self.caption_key].astype(str).tolist()
        
        # Pre-process paths: fix duplicate sketch_recvis2024 in paths
        # Path format in parquet: ./sketch_recvis2024/sketch_recvis2024/train_images/...
        # We need to extract the actual path
        processed_filepaths = []
        for fp in filepaths:
            if isinstance(fp, str):
                # Fix duplicate sketch_recvis2024
                if './sketch_recvis2024/' in fp:
                    # Remove leading ./sketch_recvis2024/
                    fixed = fp.replace('./sketch_recvis2024/', '')
                    # If there's still sketch_recvis2024, remove it
                    if fixed.startswith('sketch_recvis2024/'):
                        fixed = fixed.replace('sketch_recvis2024/', '')
                    processed_filepaths.append(fixed)
                else:
                    processed_filepaths.append(fp)
            else:
                processed_filepaths.append(fp)
        filepaths = processed_filepaths
        
        # Pre-scan file existence for directories (if filepaths are in same directory)
        # Group by directory to optimize file existence checking
        print(f"Optimizing file existence checks...")
        dir_to_files = {}
        for filepath in filepaths:
            if isinstance(filepath, str) and os.path.isabs(filepath):
                dir_path = os.path.dirname(filepath)
                if dir_path not in dir_to_files:
                    dir_to_files[dir_path] = set()
                dir_to_files[dir_path].add(os.path.basename(filepath))
        
        # Pre-scan directories (if all files are in a few directories)
        existing_files_cache = {}
        if len(dir_to_files) <= 10:  # Only pre-scan if files are in few directories
            for dir_path, files in dir_to_files.items():
                if os.path.isdir(dir_path):
                    existing_files_cache[dir_path] = set(os.listdir(dir_path))
        
        # Check file existence and build samples list
        self.samples = []
        missing_files_logged = 0
        max_missing_logs = 5  # Log first 5 missing files
        
        for filepath, caption in tqdm(zip(filepaths, captions), total=len(filepaths), desc="Building samples", leave=False):
            if isinstance(filepath, str):
                original_filepath = filepath
                # Handle both absolute and relative paths
                # If filepath is relative, try to resolve it
                if not os.path.isabs(filepath):
                    # Try to find the file in common image directories
                    # This is a fallback for relative paths in parquet files
                    parquet_dir = os.path.dirname(parquet_file)
                    # Remove leading ./ if present
                    clean_path = filepath.lstrip('./')
                    
                    possible_paths = [
                        filepath,  # Try as-is first
                        clean_path,  # Without leading ./
                        os.path.join(parquet_dir, filepath),  # Relative to parquet file
                        os.path.join(parquet_dir, clean_path),  # Relative to parquet file without ./
                    ]
                    
                    # Try common dataset directories
                    dataset_base = os.path.dirname(parquet_dir) if parquet_dir else None
                    if dataset_base:
                        possible_paths.extend([
                            os.path.join(dataset_base, filepath),
                            os.path.join(dataset_base, clean_path),
                        ])
                    
                    # Special handling for ImageNet-Sketch paths
                    # Parquet format: train_images/n01484850/img_0j6t0.jpeg or val_images/n01484850/img_1j6xn.jpeg
                    # Actual location: [path/to/MemPrivacy-preserving/]datasets/ImageNet-Sketch/sketch/n01484850/
                    # Note: Actual files may have different naming (sketch_*.JPEG vs img_*.jpeg)
                    if 'train_images/' in clean_path or 'val_images/' in clean_path:
                        # Extract the path after train_images/ or val_images/
                        if 'train_images/' in clean_path:
                            rel_path = clean_path.split('train_images/', 1)[-1]
                        elif 'val_images/' in clean_path:
                            rel_path = clean_path.split('val_images/', 1)[-1]
                        else:
                            rel_path = clean_path
                        
                        # Get directory and filename
                        rel_dir = os.path.dirname(rel_path)
                        rel_filename = os.path.basename(rel_path)
                        # Map to ImageNet-Sketch/sketch/ directory
                        sketch_base = '[path/to/MemPrivacy-preserving/]datasets/ImageNet-Sketch/sketch'
                        sketch_dir = os.path.join(sketch_base, rel_dir)
                        
                        # Try multiple filename formats (actual files may have different naming)
                        # Original filename from parquet
                        original_path = os.path.join(sketch_dir, rel_filename)
                        possible_paths.insert(0, original_path)
                        
                        # Try with uppercase extension
                        if rel_filename.lower().endswith('.jpeg'):
                            jpeg_upper = rel_filename[:-5] + '.JPEG'
                            possible_paths.insert(1, os.path.join(sketch_dir, jpeg_upper))
                        elif rel_filename.lower().endswith('.jpg'):
                            jpg_upper = rel_filename[:-4] + '.JPG'
                            possible_paths.insert(1, os.path.join(sketch_dir, jpg_upper))
                        
                        # Try sketch_* format (if filename starts with img_)
                        if rel_filename.startswith('img_'):
                            # Extract number/identifier from img_0j6t0.jpeg -> sketch_0.JPEG
                            # This is a heuristic - may need adjustment based on actual mapping
                            img_id = rel_filename.replace('img_', '').split('.')[0]
                            # Try to extract numeric part if possible
                            numeric_part = ''.join(filter(str.isdigit, img_id))
                            if numeric_part:
                                sketch_filename = f'sketch_{numeric_part}.JPEG'
                                possible_paths.insert(2, os.path.join(sketch_dir, sketch_filename))
                            # Also try with original identifier
                            sketch_filename2 = f'sketch_{img_id}.JPEG'
                            possible_paths.insert(3, os.path.join(sketch_dir, sketch_filename2))
                        
                        # Also try listing directory and matching files (as fallback)
                        if os.path.isdir(sketch_dir):
                            try:
                                dir_files = [f for f in os.listdir(sketch_dir) if os.path.isfile(os.path.join(sketch_dir, f))]
                                # If only one file in directory, use it
                                if len(dir_files) == 1:
                                    possible_paths.insert(4, os.path.join(sketch_dir, dir_files[0]))
                                elif len(dir_files) > 1:
                                    # Try to match by extracting numeric part from filename
                                    # img_0j6t0.jpeg -> try to find sketch_*.JPEG with matching number
                                    if rel_filename.startswith('img_'):
                                        img_id = rel_filename.replace('img_', '').split('.')[0]
                                        # Extract all digits from img_id
                                        digits = ''.join(filter(str.isdigit, img_id))
                                        if digits:
                                            # Try to find file with matching number
                                            for df in dir_files:
                                                if digits in df and df.endswith(('.JPEG', '.JPG', '.jpeg', '.jpg')):
                                                    possible_paths.insert(4, os.path.join(sketch_dir, df))
                                                    break
                                    # If no match found, use first image file as fallback
                                    image_files = [f for f in dir_files if f.lower().endswith(('.jpeg', '.jpg', '.png'))]
                                    if image_files:
                                        possible_paths.insert(5, os.path.join(sketch_dir, image_files[0]))
                            except (OSError, PermissionError):
                                pass
                    
                    # Try to find sketch_recvis directory
                    if 'sketch_recvis' in filepath or 'sketch_recvis' in clean_path:
                        # Fix: handle duplicate sketch_recvis2024 in path
                        # Path format: ./sketch_recvis2024/sketch_recvis2024/train_images/...
                        # We need to extract the actual relative path
                        if './sketch_recvis2024/' in clean_path:
                            # Remove the leading ./sketch_recvis2024/ prefix
                            rel_path = clean_path.replace('./sketch_recvis2024/', '')
                            # If there's still sketch_recvis2024 in the path, remove it too
                            if rel_path.startswith('sketch_recvis2024/'):
                                rel_path = rel_path.replace('sketch_recvis2024/', '')
                        else:
                            rel_path = clean_path
                        
                        # Search in common locations
                        search_dirs = [
                            '[path/to/MemPrivacy-preserving/]datasets',
                            '[path/to/MemPrivacy-preserving/]datasets/ImageNet-Sketch-Embed',
                            '[path/to/MemPrivacy-preserving/]datasets/ImageNet-Sketch',
                            parquet_dir,
                        ]
                        for search_dir in search_dirs:
                            if os.path.isdir(search_dir):
                                # Try direct path first
                                direct_path = os.path.join(search_dir, rel_path)
                                if os.path.exists(direct_path):
                                    possible_paths.append(direct_path)
                                
                                # Try to find sketch_recvis subdirectory
                                for root, dirs, files in os.walk(search_dir, followlinks=False):
                                    if 'sketch_recvis' in dirs or 'sketch' in dirs:
                                        # Try with sketch_recvis directory
                                        if 'sketch_recvis' in dirs:
                                            sketch_dir = os.path.join(root, 'sketch_recvis')
                                            possible_paths.append(os.path.join(sketch_dir, rel_path))
                                        # Try with sketch directory
                                        if 'sketch' in dirs:
                                            sketch_dir = os.path.join(root, 'sketch')
                                            possible_paths.append(os.path.join(sketch_dir, rel_path))
                                        # Also try with train_images subdirectory
                                        if 'train_images' in rel_path:
                                            train_images_path = rel_path.split('train_images/', 1)[-1] if 'train_images/' in rel_path else rel_path
                                            possible_paths.append(os.path.join(root, 'train_images', train_images_path))
                                        break
                                    # Limit search depth to avoid long walks
                                    if root.count(os.sep) - search_dir.count(os.sep) > 2:
                                        break
                    
                    # Try all possible paths
                    for possible_path in possible_paths:
                        if os.path.exists(possible_path):
                            filepath = possible_path
                            break
                
                # Use cache if available, otherwise check directly
                file_found = False
                dir_path = os.path.dirname(filepath) if os.path.isabs(filepath) else None
                if dir_path and dir_path in existing_files_cache:
                    # Fast lookup using cache
                    if os.path.basename(filepath) in existing_files_cache[dir_path]:
                        self.samples.append((filepath, caption))
                        file_found = True
                        if max_samples and len(self.samples) >= max_samples:
                            break
                elif os.path.exists(filepath):
                    # Direct check
                    self.samples.append((filepath, caption))
                    file_found = True
                    if max_samples and len(self.samples) >= max_samples:
                        break
                
                # Log missing files for debugging (but limit logging)
                if not file_found and missing_files_logged < max_missing_logs:
                    logger.warning(f"File not found (skipping): {original_filepath} (tried: {filepath})")
                    missing_files_logged += 1
            else:
                # Non-string filepath, skip
                if missing_files_logged < max_missing_logs:
                    logger.warning(f"Invalid filepath type (skipping): {type(filepath)}")
                    missing_files_logged += 1
        
        logger.info(f"Loaded {len(self.samples)} image-caption pairs from ImageNet-Sketch-Embed")
        if max_samples and len(self.samples) < max_samples:
            logger.warning(f"Only {len(self.samples)} samples available, requested {max_samples}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        filepath, caption = self.samples[idx]
        
        max_retries = 2  # Reduced retries for faster failure
        for retry in range(max_retries):
            try:
                # Load image (skip existence check since we already verified during init)
                image = Image.open(filepath).convert('RGB')
                if self.transform:
                    image = self.transform(image)
                
                # Return format compatible with webdataset: (image, text_string, metadata)
                # Note: text is returned as string, not tokenized, for compatibility with text_preprocessing
                # Use filepath as identifier (not URL) - directly from parquet file
                # Note: filepath here is the actual image path from parquet, regardless of column name
                metadata = {
                    'url': filepath,  # Keep for backward compatibility
                    'filepath': filepath,  # Primary identifier for parquet format (always use 'filepath' in metadata)
                    'image_path': filepath,  # Also include original column name for reference
                    'caption': caption
                }
                
                return image, caption, metadata  # Return caption as string, not tokenized
            except (FileNotFoundError, OSError, IOError) as e:
                # File doesn't exist or can't be read, return dummy immediately
                if retry < max_retries - 1:
                    continue
                logger.debug(f"Error loading image {filepath}: {e}")
                dummy_image = Image.new('RGB', (224, 224), color=(128, 128, 128))
                if self.transform:
                    dummy_image = self.transform(dummy_image)
                metadata = {'url': filepath, 'filepath': filepath, 'image_path': filepath, 'caption': caption}
                return dummy_image, caption, metadata  # Return caption as string
            except Exception as e:
                # Other errors, try again
                if retry < max_retries - 1:
                    continue
                logger.debug(f"Unexpected error loading image {filepath}: {e}")
                dummy_image = Image.new('RGB', (224, 224), color=(128, 128, 128))
                if self.transform:
                    dummy_image = self.transform(dummy_image)
                metadata = {'url': filepath, 'filepath': filepath, 'image_path': filepath, 'caption': caption}
                return dummy_image, caption, metadata  # Return caption as string


def get_mscoco_dataloader(images_dir, captions_file, transform, batch_size=32, num_workers=2, shuffle=False, max_samples=None):
    """
    Create a DataLoader for MSCOCO dataset.
    
    Args:
        images_dir: Directory containing MSCOCO images
        captions_file: Path to captions JSON file
        transform: Image transformation function
        batch_size: Batch size
        num_workers: Number of data loading workers
        shuffle: Whether to shuffle the data
        max_samples: Maximum number of samples to load (None for all)
        
    Returns:
        DataLoader instance
    """
    dataset = MSCOCODataset(images_dir, captions_file, transform, max_samples=max_samples)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=2 if num_workers > 0 else None
    )
    dataloader.num_samples = len(dataset)
    dataloader.num_batches = len(dataloader)
    return dataloader


def get_imagenet_sketch_dataloader(parquet_file, transform, batch_size=32, num_workers=2, shuffle=False,
                                   img_key=None, caption_key='caption', max_samples=None):
    """
    Create a DataLoader for ImageNet-Sketch-Embed dataset.
    
    Args:
        parquet_file: Path to parquet file
        transform: Image transformation function
        batch_size: Batch size
        num_workers: Number of data loading workers
        shuffle: Whether to shuffle the data
        img_key: Column name for image paths
        caption_key: Column name for captions
        max_samples: Maximum number of samples to load (None for all)
        
    Returns:
        DataLoader instance
    """
    # Auto-detect image key if not provided (try common names)
    if img_key is None:
        img_key = 'filepath'  # Default, will auto-detect if not found
    
    dataset = ImageNetSketchEmbedDataset(parquet_file, transform, img_key, caption_key, max_samples=max_samples)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=2 if num_workers > 0 else None
    )
    dataloader.num_samples = len(dataset)
    dataloader.num_batches = len(dataloader)
    return dataloader


class Flickr8kSketchDataset(Dataset):
    """
    Dataset loader for Flickr8k_sketch format.
    
    Expected structure:
    - Images directory: /path/to/Flickr8k_sketch/Images/
    - Captions file: /path/to/Flickr8k_sketch/captions.txt (CSV format with image,caption columns)
    - Each image has 5 captions, we select the first one
    """
    
    def __init__(self, images_dir, captions_file, transform=None, max_samples=None):
        """
        Initialize Flickr8k_sketch dataset.
        
        Args:
            images_dir: Directory containing Flickr8k_sketch images
            captions_file: Path to captions.txt file (CSV format)
            transform: Image transformation function
            max_samples: Maximum number of samples to load (None for all)
        """
        self.images_dir = images_dir
        self.transform = transform
        
        print(f"Loading Flickr8k_sketch captions from {captions_file}...")
        # Load captions from CSV file
        df = pd.read_csv(captions_file)
        
        print(f"Building image-caption mappings...")
        # Group by image filename and select the first caption for each image
        # Since each image has 5 captions, we group by image and take the first one
        image_to_first_caption = {}
        for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing captions", leave=False):
            image_name = row['image']
            caption = row['caption']
            # Only keep the first caption for each image
            if image_name not in image_to_first_caption:
                image_to_first_caption[image_name] = caption
        
        # Create list of (image_filename, caption) pairs
        print(f"Creating sample list...")
        # Pre-list all files in directory for faster existence checking
        print(f"Pre-scanning image directory for faster lookup...")
        existing_files = set()
        if os.path.isdir(self.images_dir):
            # List all files in directory (one-time operation)
            for file in os.listdir(self.images_dir):
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    existing_files.add(file)
        
        print(f"Found {len(existing_files)} files in directory. Building sample list...")
        self.samples = []
        for image_name, caption in tqdm(image_to_first_caption.items(), desc="Creating samples", leave=False):
            # Check if file exists using pre-scanned set
            if image_name in existing_files:
                image_path = os.path.join(self.images_dir, image_name)
                self.samples.append((image_name, caption))
                if max_samples and len(self.samples) >= max_samples:
                    break
        
        logger.info(f"Loaded {len(self.samples)} image-caption pairs from Flickr8k_sketch")
        if max_samples and len(self.samples) < max_samples:
            logger.warning(f"Only {len(self.samples)} samples available, requested {max_samples}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        image_name, caption = self.samples[idx]
        image_path = os.path.join(self.images_dir, image_name)
        
        max_retries = 2  # Reduced retries for faster failure
        for retry in range(max_retries):
            try:
                # Load image (skip existence check since we already verified during init)
                image = Image.open(image_path).convert('RGB')
                if self.transform:
                    image = self.transform(image)
                
                # Return format compatible with webdataset: (image, text_string, metadata)
                # Note: text is returned as string, not tokenized, for compatibility with text_preprocessing
                # Use filename as identifier
                metadata = {
                    'filename': image_name,  # Use filename as primary identifier
                    'image_path': image_path,  # Full path for reference
                    'caption': caption
                }
                
                return image, caption, metadata  # Return caption as string, not tokenized
            except (FileNotFoundError, OSError, IOError) as e:
                # File doesn't exist or can't be read, return dummy immediately
                if retry < max_retries - 1:
                    continue
                logger.debug(f"Error loading image {image_path}: {e}")
                dummy_image = Image.new('RGB', (224, 224), color=(128, 128, 128))
                if self.transform:
                    dummy_image = self.transform(dummy_image)
                metadata = {'filename': image_name, 'image_path': image_path, 'caption': caption}
                return dummy_image, caption, metadata  # Return caption as string
            except Exception as e:
                # Other errors, try again
                if retry < max_retries - 1:
                    continue
                logger.debug(f"Unexpected error loading image {image_path}: {e}")
                dummy_image = Image.new('RGB', (224, 224), color=(128, 128, 128))
                if self.transform:
                    dummy_image = self.transform(dummy_image)
                metadata = {'filename': image_name, 'image_path': image_path, 'caption': caption}
                return dummy_image, caption, metadata  # Return caption as string


def get_flickr8k_sketch_dataloader(images_dir, captions_file, transform, batch_size=32, num_workers=2, shuffle=False, max_samples=None):
    """
    Create a DataLoader for Flickr8k_sketch dataset.
    
    Args:
        images_dir: Directory containing Flickr8k_sketch images
        captions_file: Path to captions.txt file (CSV format)
        transform: Image transformation function
        batch_size: Batch size
        num_workers: Number of data loading workers
        shuffle: Whether to shuffle the data
        max_samples: Maximum number of samples to load (None for all)
        
    Returns:
        DataLoader instance
    """
    dataset = Flickr8kSketchDataset(images_dir, captions_file, transform, max_samples=max_samples)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=2 if num_workers > 0 else None
    )
    dataloader.num_samples = len(dataset)
    dataloader.num_batches = len(dataloader)
    return dataloader

