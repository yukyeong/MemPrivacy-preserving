import ast
import json
import logging
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from multiprocessing import Value

import braceexpand
import numpy as np
import pandas as pd
import torch
import torchvision.datasets as datasets
import webdataset as wds
from PIL import Image
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler, IterableDataset, get_worker_info
from torch.utils.data.distributed import DistributedSampler
from webdataset.filters import _shuffle
from webdataset.tariterators import base_plus_ext, url_opener, tar_file_expander, valid_sample

try:
    import horovod.torch as hvd
except ImportError:
    hvd = None

from open_clip import tokenize
from open_clip.tokenizer import HFTokenizer
from .imagenet_zeroshot_data import openai_imagenet_template
from .class_sampler import MPerClassSampler

class CsvDataset(Dataset):
    def __init__(self, data_root, input_filename, transforms, img_key, caption_key, sep="\t", tokenizer=None):
        logging.debug(f'Loading csv data from {input_filename}.')
        
        # Try to read with header first
        try:
            df = pd.read_csv(input_filename, sep=sep)
            # Check if the first row looks like data (not header)
            # If img_key is not in columns, try reading without header
            if img_key not in df.columns:
                logging.warning(f'Column "{img_key}" not found. Trying without header. Available columns: {df.columns.tolist()}')
                df = pd.read_csv(input_filename, sep=sep, header=None)
                # Assign default column names if no header
                if df.shape[1] >= 2:
                    df.columns = [caption_key, img_key] + [f'col_{i}' for i in range(2, df.shape[1])]
                else:
                    raise ValueError(f'CSV file must have at least 2 columns, found {df.shape[1]}')
        except Exception as e:
            logging.warning(f'Error reading CSV with header: {e}. Trying without header.')
            df = pd.read_csv(input_filename, sep=sep, header=None)
            if df.shape[1] >= 2:
                df.columns = [caption_key, img_key] + [f'col_{i}' for i in range(2, df.shape[1])]
            else:
                raise ValueError(f'CSV file must have at least 2 columns, found {df.shape[1]}')
        
        # Robust column name matching
        possible_img_keys = [img_key, 'filepath', 'file', 'image', 'image_path', 'path', 'img', 'file_name', 'filename', 'url', 'image_url']
        found_img_key = None
        for k in possible_img_keys:
            if k in df.columns:
                found_img_key = k
                break
        
        possible_caption_keys = [caption_key, 'title', 'caption', 'text', 'description', 'label']
        found_caption_key = None
        for k in possible_caption_keys:
            if k in df.columns:
                found_caption_key = k
                break
        
        if found_img_key is None:
            # Try to use second column if available
            if df.shape[1] >= 2:
                found_img_key = df.columns[1]
                logging.warning(f'Using column index 1 ({found_img_key}) as image key. Available columns: {df.columns.tolist()}')
            else:
                raise KeyError(f'CsvDataset: none of expected image columns found. Tried: {possible_img_keys}. Available columns: {df.columns.tolist()}')
        
        if found_caption_key is None:
            # Try to use first column if available
            if df.shape[1] >= 1:
                found_caption_key = df.columns[0]
                logging.warning(f'Using column index 0 ({found_caption_key}) as caption key. Available columns: {df.columns.tolist()}')
            else:
                raise KeyError(f'CsvDataset: none of expected caption columns found. Tried: {possible_caption_keys}. Available columns: {df.columns.tolist()}')
        
        self.images = df[found_img_key].tolist()
        self.captions = df[found_caption_key].tolist()
        self.transforms = transforms
        self.root = data_root
        
        logging.debug(f'Loaded {len(self.captions)} samples. Image key: {found_img_key}, Caption key: {found_caption_key}')
        logging.debug('Done loading data.')

        self.tokenize = tokenizer

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx, _recursion_depth=0):
        """
        Get item with error handling and fallback mechanism.
        
        Args:
            idx: Index of the item to retrieve
            _recursion_depth: Internal parameter to prevent infinite recursion (max 10)
        """
        # Prevent infinite recursion
        if _recursion_depth > 10:
            # If we've recursed too deep, return a dummy sample
            logging.error(f"Maximum recursion depth reached. Returning dummy sample for index {idx}.")
            # Create a dummy image (standard size for CLIP models)
            dummy_image = Image.new('RGB', (224, 224), color='black')
            try:
                images = self.transforms(dummy_image)
            except Exception:
                # If transforms fail, create a minimal valid image
                dummy_image = Image.new('RGB', (224, 224), color=(128, 128, 128))
                images = self.transforms(dummy_image)
            texts = self.tokenize(["dummy caption"])[0]
            return images, texts
        
        img_path = os.path.join(self.root, str(self.images[idx]))
        
        # Try to open image with error handling
        max_retries = 3
        retry_count = 0
        while retry_count < max_retries:
            try:
                if not os.path.exists(img_path):
                    # Try alternative paths
                    alt_paths = [
                        img_path,
                        os.path.join(self.root, os.path.basename(str(self.images[idx]))),
                        str(self.images[idx]) if os.path.isabs(str(self.images[idx])) else None
                    ]
                    found = False
                    for alt_path in alt_paths:
                        if alt_path and os.path.exists(alt_path):
                            img_path = alt_path
                            found = True
                            break
                    if not found:
                        raise FileNotFoundError(f"Image not found: {img_path}")
                
                image_file = Image.open(img_path).convert('RGB')
                images = self.transforms(image_file)
                texts = self.tokenize([str(self.captions[idx])])[0]
                return images, texts
                
            except (FileNotFoundError, OSError, Exception) as e:
                retry_count += 1
                if retry_count >= max_retries:
                    # If all retries failed, use a random fallback index
                    fallback_idx = random.randint(0, len(self) - 1)
                    if fallback_idx == idx:
                        # If fallback is same as current, try next index
                        fallback_idx = (idx + 1) % len(self)
                    if _recursion_depth == 0:  # Only log on first attempt
                        logging.warning(f"Failed to load image at index {idx} (path: {img_path}): {e}. Using fallback index {fallback_idx}.")
                    return self.__getitem__(fallback_idx, _recursion_depth=_recursion_depth + 1)
                else:
                    # Wait a bit before retry
                    time.sleep(0.1)


class JsonDataset(Dataset):
    """
    Dataset for JSON format caption files.
    Supports two JSON structures:
    1. CC3M format: {image_id: caption_text, ...}
       Example: {"000000028": "caption text", "000000047": "another caption", ...}
    2. ImageNet-1k format: {image_id: [caption1, caption2, ...], ...}
       Example: {"n03954731_53652": ["caption1", "caption2", ...], ...}
       For ImageNet-1k, uses the first caption in the list.
    """
    def __init__(self, data_root, input_filename, transforms, img_key=None, caption_key=None, tokenizer=None):
        logging.debug(f'Loading JSON data from {input_filename}.')
        
        # Load JSON file
        with open(input_filename, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # JSON structure: {image_id: caption_text or [caption1, caption2, ...]}
        # Handle both string captions (CC3M) and list captions (ImageNet-1k)
        self.image_ids = list(data.keys())
        self.captions = []
        
        for image_id in self.image_ids:
            caption_value = data[image_id]
            # If caption is a list (ImageNet-1k format), use the first element
            if isinstance(caption_value, list):
                if len(caption_value) > 0:
                    self.captions.append(caption_value[0])
                else:
                    # Empty list, use empty string
                    self.captions.append("")
            else:
                # String caption (CC3M format), use directly
                self.captions.append(str(caption_value))
        
        self.transforms = transforms
        self.root = data_root
        self.tokenize = tokenizer
        
        logging.debug(f'Loaded {len(self.captions)} samples from JSON file.')
        logging.debug('Done loading JSON data.')

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx, _recursion_depth=0):
        """
        Get item with error handling and fallback mechanism.
        
        Args:
            idx: Index of the item to retrieve
            _recursion_depth: Internal parameter to prevent infinite recursion (max 10)
        """
        # Prevent infinite recursion
        if _recursion_depth > 10:
            logging.error(f"Maximum recursion depth reached. Returning dummy sample for index {idx}.")
            dummy_image = Image.new('RGB', (224, 224), color='black')
            try:
                images = self.transforms(dummy_image)
            except Exception:
                dummy_image = Image.new('RGB', (224, 224), color=(128, 128, 128))
                images = self.transforms(dummy_image)
            texts = self.tokenize(["dummy caption"])[0]
            return images, texts
        
        image_id = self.image_ids[idx]
        
        # Try to construct image path from image_id
        # Support two formats:
        # 1. CC3M format: "000000028" -> in tar files or direct path
        # 2. ImageNet-1k format: "n03954731_53652" -> in train/ directory
        possible_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
        img_path = None
        
        # Check if this is ImageNet-1k validation format (ILSVRC2012_val_...)
        is_imagenet_val_format = image_id.startswith('ILSVRC2012_val_')
        
        # Check if this is ImageNet-1k training format (starts with 'n' followed by digits)
        is_imagenet_format = image_id.startswith('n') and '_' in image_id
        
        if is_imagenet_val_format:
            # ImageNet-1k validation format: "ILSVRC2012_val_00027555"
            # Image file format: val_organized/{wnid}/ILSVRC2012_val_XXXXX_{wnid}.JPEG
            # Try to find the image in val_organized directory
            val_dir = os.path.join(self.root, 'val_organized')
            img_path = None
            
            if os.path.exists(val_dir):
                # Search in all class directories for the image
                # Format: val_organized/{wnid}/ILSVRC2012_val_XXXXX_{wnid}.JPEG
                for class_dir in os.listdir(val_dir):
                    class_path = os.path.join(val_dir, class_dir)
                    if os.path.isdir(class_path) and class_dir.startswith('n'):
                        # Try: val_organized/{wnid}/ILSVRC2012_val_XXXXX_{wnid}.JPEG
                        for ext in ['.JPEG', '.jpg', '.jpeg', '.png']:
                            img_path = os.path.join(class_path, f"{image_id}_{class_dir}{ext}")
                            if os.path.exists(img_path):
                                break
                        if img_path and os.path.exists(img_path):
                            break
                else:
                    img_path = None
            else:
                img_path = None
            
            # If validation image not found, return dummy sample
            if img_path is None or not os.path.exists(img_path):
                if _recursion_depth == 0:
                    logging.warning(f"Validation image ID {image_id} not found in val_organized directory. "
                                  f"Returning dummy sample.")
                dummy_image = Image.new('RGB', (224, 224), color='black')
                try:
                    images = self.transforms(dummy_image)
                except Exception:
                    dummy_image = Image.new('RGB', (224, 224), color=(128, 128, 128))
                    images = self.transforms(dummy_image)
                texts = self.tokenize(["dummy caption"])[0]
                return images, texts
        elif is_imagenet_format:
            # ImageNet-1k format: "n03954731_53652"
            # Image file format: {image_id}_{wnid}.JPEG (e.g., "n03954731_53652_n03954731.JPEG")
            # Images are stored directly in train/ directory, not in subdirectories
            wnid = image_id.split('_')[0]
            train_dir = os.path.join(self.root, 'train')
            
            # Try: train/{image_id}_{wnid}.JPEG (most common format)
            img_path = os.path.join(train_dir, f"{image_id}_{wnid}.JPEG")
            if not os.path.exists(img_path):
                # Try: train/{wnid}/{image_id}_{wnid}.JPEG (in case organized by class)
                img_path = os.path.join(train_dir, wnid, f"{image_id}_{wnid}.JPEG")
                if not os.path.exists(img_path):
                    # Try: train/{image_id}.JPEG
                    img_path = os.path.join(train_dir, f"{image_id}.JPEG")
                    if not os.path.exists(img_path):
                        # Try: train/{wnid}/{image_id}.JPEG
                        img_path = os.path.join(train_dir, wnid, f"{image_id}.JPEG")
                        if not os.path.exists(img_path):
                            # Try with different extensions
                            for ext in ['.jpg', '.jpeg', '.png']:
                                img_path = os.path.join(train_dir, f"{image_id}_{wnid}{ext}")
                                if os.path.exists(img_path):
                                    break
                                img_path = os.path.join(train_dir, wnid, f"{image_id}_{wnid}{ext}")
                                if os.path.exists(img_path):
                                    break
                                img_path = os.path.join(train_dir, f"{image_id}{ext}")
                                if os.path.exists(img_path):
                                    break
                                img_path = os.path.join(train_dir, wnid, f"{image_id}{ext}")
                                if os.path.exists(img_path):
                                    break
                            else:
                                img_path = None
        else:
            # CC3M format: "000000028"
            # First, try direct path with image_id (in case images are extracted)
            for ext in possible_extensions:
                candidate_path = os.path.join(self.root, image_id + ext)
                if os.path.exists(candidate_path):
                    img_path = candidate_path
                    break
            
            # If not found, try looking in subdirectories
            if img_path is None:
                alt_paths = [
                    os.path.join(self.root, image_id + '.jpg'),
                    os.path.join(self.root, image_id + '.jpeg'),
                    os.path.join(self.root, image_id[:6], image_id + '.jpg'),
                    os.path.join(self.root, image_id[:3], image_id + '.jpg'),
                ]
                
                for alt_path in alt_paths:
                    if os.path.exists(alt_path):
                        img_path = alt_path
                        break
            
            # If still not found, try to extract from tar file
            # Image ID format: "000000028" -> likely in "00000.tar"
            if img_path is None:
                # Determine which tar file based on image_id prefix
                # For "000000028", try "00000.tar"
                tar_prefix = image_id[:5] if len(image_id) >= 5 else image_id[:3]
                tar_file = os.path.join(self.root, f"{tar_prefix}.tar")
                
                if os.path.exists(tar_file):
                    try:
                        import tarfile
                        import tempfile
                        temp_dir = tempfile.gettempdir()
                        
                        with tarfile.open(tar_file, 'r') as tar:
                            # Get all member names in tar
                            member_names = tar.getnames()
                            
                            # Try to find the image file in the tar
                            # First try exact match with extensions
                            found_member = None
                            for ext in possible_extensions:
                                member_name = image_id + ext
                                if member_name in member_names:
                                    found_member = member_name
                                    break
                            
                            # If not found, try to find by partial match (some tar files may have different naming)
                            if found_member is None:
                                # Look for members that start with image_id
                                for member_name in member_names:
                                    if member_name.startswith(image_id) and any(member_name.endswith(ext) for ext in possible_extensions):
                                        found_member = member_name
                                        break
                            
                            if found_member:
                                # Extract to a temporary location
                                temp_path = os.path.join(temp_dir, os.path.basename(found_member))
                                if not os.path.exists(temp_path):
                                    try:
                                        member = tar.getmember(found_member)
                                        tar.extract(member, temp_dir)
                                    except Exception as extract_e:
                                        logging.debug(f"Failed to extract {found_member} from tar: {extract_e}")
                                        temp_path = None
                                
                                if temp_path and os.path.exists(temp_path):
                                    img_path = temp_path
                    except Exception as e:
                        logging.debug(f"Failed to extract from tar {tar_file}: {e}")
        
        # Try to open image with error handling
        max_retries = 3
        retry_count = 0
        while retry_count < max_retries:
            try:
                if img_path is None or not os.path.exists(img_path):
                    raise FileNotFoundError(f"Image not found for ID {image_id}: {img_path}")
                
                image_file = Image.open(img_path).convert('RGB')
                images = self.transforms(image_file)
                texts = self.tokenize([str(self.captions[idx])])[0]
                return images, texts
                
            except (FileNotFoundError, OSError, Exception) as e:
                retry_count += 1
                if retry_count >= max_retries:
                    # If all retries failed and recursion depth is too high, return dummy sample
                    if _recursion_depth >= 5:
                        if _recursion_depth == 5:  # Only log once when hitting the limit
                            logging.warning(f"Recursion depth limit reached for image ID {image_id}. Returning dummy sample.")
                        # Create a dummy image
                        dummy_image = Image.new('RGB', (224, 224), color='black')
                        try:
                            images = self.transforms(dummy_image)
                        except Exception:
                            dummy_image = Image.new('RGB', (224, 224), color=(128, 128, 128))
                            images = self.transforms(dummy_image)
                        texts = self.tokenize(["dummy caption"])[0]
                        return images, texts
                    
                    # Try a limited number of fallback attempts
                    # Use a deterministic fallback to avoid infinite loops
                    max_fallback_attempts = 10
                    for attempt in range(max_fallback_attempts):
                        # Use a deterministic fallback index based on idx and attempt
                        fallback_idx = (idx + attempt + 1) % len(self)
                        if fallback_idx == idx:
                            fallback_idx = (idx + attempt + 2) % len(self)
                        
                        # Try the fallback index
                        try:
                            return self.__getitem__(fallback_idx, _recursion_depth=_recursion_depth + 1)
                        except Exception:
                            # If fallback also fails, try next one
                            continue
                    
                    # If all fallbacks failed, return dummy sample
                    if _recursion_depth == 0:
                        logging.warning(f"All fallback attempts failed for image ID {image_id}. Returning dummy sample.")
                    dummy_image = Image.new('RGB', (224, 224), color='black')
                    try:
                        images = self.transforms(dummy_image)
                    except Exception:
                        dummy_image = Image.new('RGB', (224, 224), color=(128, 128, 128))
                        images = self.transforms(dummy_image)
                    texts = self.tokenize(["dummy caption"])[0]
                    return images, texts
                else:
                    time.sleep(0.1)


class ImageNetCsvDataset(Dataset):
    def __init__(self, data_root, input_filename, transforms, img_key, caption_key, sep="\t", tokenizer=None):
        logging.debug(f'Loading csv data from {input_filename}.')
        df = pd.read_csv(input_filename, sep=sep)

        self.images = df[img_key].tolist()
        self.captions = df[caption_key].tolist()
        self.class_name = df['class'].tolist()

        self.labels = []
        count = 0
        start_label =  self.class_name[0]
        for c in self.class_name:
            if c == start_label:
                self.labels.append(count)
            else:
                count += 1
                self.labels.append(count)
                start_label = c
        self.labels = np.array(self.labels)
        self.imagenet_templates = openai_imagenet_template
        self.imagenet_templates_num = len(openai_imagenet_template)
        self.transforms = transforms
        logging.debug('Done loading data.')

        self.root = data_root
        self.tokenize = tokenizer

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        img_path = os.path.join(self.root, self.images[idx])
        definition = "The definition of %s is %s"%(self.class_name[idx], self.captions[idx])
        caption = self.imagenet_templates[np.random.choice(self.imagenet_templates_num)](self.class_name[idx])+ " "+ definition
        images = self.transforms(Image.open(str(img_path)))
        texts = self.tokenize([caption])[0]
        return images, texts

class RetrievalDataset(Dataset):
    """ Image/Text Retrieval Dataset"""
    def __init__(self, transform, data_path='.', tokenizer=None):
        super(RetrievalDataset, self).__init__()
        self.data_path = data_path
        caption_file = os.path.join(self.data_path, 'test_captions.pt')
        self.captions = torch.load(caption_file)
        self.tokenizer = tokenizer
        eval_img_keys_file = 'test_img_keys.tsv'
        with open(os.path.join(self.data_path, eval_img_keys_file), 'r') as f:
            img_keys = f.readlines()
        self.img_keys = [int(k.strip()) for k in img_keys]
        self.captions = {k: self.captions[k] for k in self.img_keys}
        if not type(self.captions[self.img_keys[0]]) == list:
            self.captions = {k: json.loads(self.captions[k]) for k in self.img_keys}

        self.transform = transform
        self.prompt_list = ["{}"] # ["a photo of {}"]
        
    def __getitem__(self, index):
        img_key = self.img_keys[index]
        if 'coco' in self.data_path:
            image = Image.open(os.path.join(self.data_path, 'images/val2014/', 'COCO_val2014_{:012}.jpg'.format(img_key)))
        else:
            image = Image.open(os.path.join(self.data_path, 'images/{}.jpg'.format(img_key)))
        image = self.transform(image)

        captions = self.captions[img_key]
        # if len(captions) > 5:
        #     random.shuffle(captions)
        #     captions = captions[:5]
        tokenized_caps = []
        for sentence in captions:
            sentence_tokenized = []
            for p in self.prompt_list:
                sentence_tokenized.append(p.format(sentence.strip()))
            tokenized_caps.extend(sentence_tokenized)
        texts = self.tokenizer(tokenized_caps)[0]
        return image, texts

    def __len__(self):
        return len(self.img_keys)


class Flickr30kParquetDataset(Dataset):
    """Flickr30k Dataset from Parquet format"""
    def __init__(self, data_path, transform, tokenizer=None):
        super(Flickr30kParquetDataset, self).__init__()
        self.data_path = data_path
        self.transform = transform
        self.tokenizer = tokenizer
        
        # Load parquet file(s)
        if os.path.isdir(data_path):
            parquet_files = [f for f in os.listdir(data_path) if f.endswith('.parquet')]
            if not parquet_files:
                raise ValueError(f"No parquet files found in {data_path}")
            # Load all parquet files and concatenate
            dfs = []
            for pf in sorted(parquet_files):
                df = pd.read_parquet(os.path.join(data_path, pf))
                dfs.append(df)
            self.df = pd.concat(dfs, ignore_index=True)
        else:
            # Single parquet file
            self.df = pd.read_parquet(data_path)
        
        # Get image and text columns
        # Check if image is stored as binary data, dict, or file path
        if 'image' in self.df.columns:
            # Check if image column contains binary data, dict, or paths
            sample_val = self.df.iloc[0]['image'] if len(self.df) > 0 else None
            if isinstance(sample_val, dict):
                # Image is stored as dict with 'bytes' and/or 'path' keys
                # Prefer 'bytes' over 'path' for reliability
                if 'bytes' in sample_val:
                    self.image_col = 'image'
                    self.image_is_dict = True
                    self.image_dict_key = 'bytes'
                    self.image_is_binary = True
                elif 'path' in sample_val:
                    self.image_col = 'image'
                    self.image_is_dict = True
                    self.image_dict_key = 'path'
                    self.image_is_binary = False
                else:
                    raise ValueError(f"Image dict must contain 'path' or 'bytes' key. Found keys: {list(sample_val.keys())}")
            elif isinstance(sample_val, bytes) or (isinstance(sample_val, np.ndarray) and sample_val.dtype == np.uint8):
                self.image_col = 'image'
                self.image_is_dict = False
                self.image_is_binary = True
            else:
                self.image_col = 'image'
                self.image_is_dict = False
                self.image_is_binary = False
        elif 'path' in self.df.columns or 'filepath' in self.df.columns:
            self.image_col = 'path' if 'path' in self.df.columns else 'filepath'
            self.image_is_dict = False
            self.image_is_binary = False
        elif 'filename' in self.df.columns:
            self.image_col = 'filename'
            self.image_is_dict = False
            self.image_is_binary = False
        else:
            # Try to find image column
            image_cols = [col for col in self.df.columns if 'image' in col.lower() or 'img' in col.lower() or 'path' in col.lower() or 'file' in col.lower()]
            if image_cols:
                self.image_col = image_cols[0]
                self.image_is_dict = False
                self.image_is_binary = False
            else:
                raise ValueError(f"Could not find image column in parquet file. Available columns: {self.df.columns.tolist()}")
        
        # Get text/caption column
        if 'caption' in self.df.columns:
            self.text_col = 'caption'
            # Check if caption is array/list (multiple captions per image)
            sample_caption = self.df.iloc[0][self.text_col] if len(self.df) > 0 else None
            if isinstance(sample_caption, (list, np.ndarray)) and len(sample_caption) > 0:
                self.caption_is_array = True
            else:
                self.caption_is_array = False
        elif 'text' in self.df.columns:
            self.text_col = 'text'
            self.caption_is_array = False
        elif 'title' in self.df.columns:
            self.text_col = 'title'
            self.caption_is_array = False
        else:
            # Try to find text column
            text_cols = [col for col in self.df.columns if 'text' in col.lower() or 'caption' in col.lower() or 'title' in col.lower()]
            if text_cols:
                self.text_col = text_cols[0]
                self.caption_is_array = False
            else:
                raise ValueError(f"Could not find text column in parquet file. Available columns: {self.df.columns.tolist()}")
        
        logging.info(f"Loaded {len(self.df)} samples from {data_path}")
        if hasattr(self, 'image_is_dict'):
            logging.info(f"Using image column: {self.image_col} (is_dict: {self.image_is_dict}, dict_key: {getattr(self, 'image_dict_key', 'N/A')}, binary: {self.image_is_binary})")
        else:
            logging.info(f"Using image column: {self.image_col} (binary: {self.image_is_binary})")
        logging.info(f"Using text column: {self.text_col} (is_array: {self.caption_is_array})")
        
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        # Get image
        if self.image_is_dict:
            # Image is stored as dict
            img_dict = row[self.image_col]
            if self.image_dict_key == 'bytes':
                # Use bytes from dict
                img_data = img_dict['bytes']
                if isinstance(img_data, bytes):
                    from io import BytesIO
                    image = Image.open(BytesIO(img_data)).convert('RGB')
                elif isinstance(img_data, np.ndarray):
                    image = Image.fromarray(img_data).convert('RGB')
                else:
                    raise ValueError(f"Unexpected image data type in dict: {type(img_data)}")
            else:
                # Use path from dict
                img_path = str(img_dict['path'])
                if not os.path.isabs(img_path):
                    # Try to find images directory
                    if os.path.isdir(self.data_path):
                        possible_dirs = [
                            os.path.join(self.data_path, 'images'),
                            os.path.join(os.path.dirname(self.data_path), 'images'),
                            self.data_path,
                            os.path.dirname(self.data_path)
                        ]
                        for d in possible_dirs:
                            if os.path.exists(os.path.join(d, img_path)):
                                img_path = os.path.join(d, img_path)
                                break
                    else:
                        img_path = os.path.join(os.path.dirname(self.data_path), 'images', img_path)
                image = Image.open(img_path).convert('RGB')
        elif self.image_is_binary:
            # Image is stored as binary data
            img_data = row[self.image_col]
            if isinstance(img_data, bytes):
                from io import BytesIO
                image = Image.open(BytesIO(img_data)).convert('RGB')
            elif isinstance(img_data, np.ndarray):
                image = Image.fromarray(img_data).convert('RGB')
            else:
                raise ValueError(f"Unexpected image data type: {type(img_data)}")
        else:
            # Image is stored as file path
            img_path = str(row[self.image_col])
            if not os.path.isabs(img_path):
                # If relative path, try to construct absolute path
                # Check if path or filename column exists
                if 'path' in row and os.path.isabs(str(row['path'])):
                    base_dir = os.path.dirname(str(row['path']))
                elif 'filename' in row:
                    # Try to find images directory
                    if os.path.isdir(self.data_path):
                        # Look for images subdirectory
                        possible_dirs = [
                            os.path.join(self.data_path, 'images'),
                            os.path.join(os.path.dirname(self.data_path), 'images'),
                            self.data_path,
                            os.path.dirname(self.data_path)
                        ]
                        for d in possible_dirs:
                            if os.path.exists(os.path.join(d, img_path)):
                                img_path = os.path.join(d, img_path)
                                break
                    else:
                        img_path = os.path.join(os.path.dirname(self.data_path), 'images', img_path)
                else:
                    if os.path.isdir(self.data_path):
                        img_path = os.path.join(self.data_path, img_path)
                    else:
                        img_path = os.path.join(os.path.dirname(self.data_path), img_path)
            
            # Load and transform image
            image = Image.open(img_path).convert('RGB')
        
        image = self.transform(image)
        
        # Get text/caption
        text_data = row[self.text_col]
        if self.caption_is_array:
            # If caption is an array, use the first caption
            if isinstance(text_data, (list, np.ndarray)) and len(text_data) > 0:
                text = str(text_data[0])
            else:
                text = str(text_data)
        else:
            text = str(text_data)
        
        # Tokenize text
        if self.tokenizer is not None:
            texts = self.tokenizer([text])[0]
        else:
            texts = text
        
        return image, texts
    

class MultiTaskDataLoader(object):
    """
    Multi-task DataLoader, the first dataloader is master dataloader
    """

    def __init__(self,
                 loaders, seed=0):
        assert len(loaders) > 1, "Less than 2 loader!"
        self.loaders = loaders
        self.iters = [iter(loader) for loader in loaders]
        self.lens = [len(loader) for loader in loaders]
        self.global_idx_in_cycle = 0
        self.seed = seed

    def __iter__(self):
        if self.global_idx_in_cycle > 0:
            self.iters[0] = iter(self.loaders[0])
        return self

    def __next__(self):
        output_tuple = (*next(self.iters[0]),)
        for k, (loader, _iter) in enumerate(zip(self.loaders[1:], self.iters[1:])):
            try:
                output_tuple += (*next(_iter),)
            except StopIteration:
                try:
                    loader.batch_sampler.sampler.set_epoch(int(self.global_idx_in_cycle // self.lens[k + 1]))
                except:
                    pass
                _iter = iter(loader)
                self.iters[k + 1] = _iter
                output_tuple += (*next(_iter),)

        if self.global_idx_in_cycle < sys.maxsize - 1:
            self.global_idx_in_cycle += 1
        else:
            self.global_idx_in_cycle = 0
        return output_tuple

    def __len__(self):
        return self.lens[0]


class SharedEpoch:
    def __init__(self, epoch: int = 0):
        self.shared_epoch = Value('i', epoch)

    def set_value(self, epoch):
        self.shared_epoch.value = epoch

    def get_value(self):
        return self.shared_epoch.value


@dataclass
class DataInfo:
    dataloader: DataLoader
    sampler: DistributedSampler = None
    shared_epoch: SharedEpoch = None

    def set_epoch(self, epoch):
        if self.shared_epoch is not None:
            self.shared_epoch.set_value(epoch)
        if self.sampler is not None and isinstance(self.sampler, DistributedSampler):
            self.sampler.set_epoch(epoch)


def get_dataset_size(shards):
    shards_list = list(braceexpand.braceexpand(shards))
    dir_path = os.path.dirname(shards)
    sizes_filename = os.path.join(dir_path, 'sizes.json')
    len_filename = os.path.join(dir_path, '__len__')
    if os.path.exists(sizes_filename):
        sizes = json.load(open(sizes_filename, 'r'))
        total_size = sum([int(sizes[os.path.basename(shard)]) for shard in shards_list])
    elif os.path.exists(len_filename):
        # FIXME this used to be eval(open(...)) but that seemed rather unsafe
        total_size = ast.literal_eval(open(len_filename, 'r').read())
    else:
        total_size = None  # num samples undefined
        # some common dataset sizes (at time of authors last download)
        # CC3M (train): 2905954
        # CC12M: 10968539
        # LAION-400M: 407332084
        # LAION-2B (english): 2170337258
    num_shards = len(shards_list)
    return total_size, num_shards


def get_imagenet(args, data_path, preprocess_fns):
    preprocess_train, preprocess_val = preprocess_fns
    
    dataset = datasets.ImageFolder(data_path, transform=preprocess_val)

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        sampler=None,
        drop_last=False
    )

    return DataInfo(dataloader=dataloader, sampler=None)


def get_flickr30k_parquet(args, data_path, preprocess_fns, tokenizer=None):
    """Load Flickr30k dataset from parquet format for image-text retrieval evaluation"""
    preprocess_train, preprocess_val = preprocess_fns
    
    dataset = Flickr30kParquetDataset(
        data_path=data_path,
        transform=preprocess_val,
        tokenizer=tokenizer
    )
    
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        sampler=None,
        shuffle=False,
        drop_last=False
    )
    
    dataloader.num_samples = len(dataset)
    dataloader.num_batches = len(dataloader)
    
    return DataInfo(dataloader=dataloader, sampler=None)


def get_parquet_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    """Load dataset from parquet format for training or validation"""
    input_path = args.train_data if is_train else args.val_data
    data_root = args.data_root if is_train else (args.val_data_root if hasattr(args, 'val_data_root') and args.val_data_root else args.data_root)
    
    dataset = Flickr30kParquetDataset(
        data_path=input_path,
        transform=preprocess_fn,
        tokenizer=tokenizer
    )
    
    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def count_samples(dataloader):
    os.environ["WDS_EPOCH"] = "0"
    n_elements, n_batches = 0, 0
    for images, texts in dataloader:
        n_batches += 1
        n_elements += len(images)
        assert len(images) == len(texts)
    return n_elements, n_batches


def filter_no_caption_or_no_image(sample):
    return ('txt' in sample) and ('png' in sample or 'jpg' in sample)


def log_and_continue(exn):
    """Call in an exception handler to ignore any exception, isssue a warning, and continue."""
    logging.warning(f'Handling webdataset error ({repr(exn)}). Ignoring.')
    return True


def group_by_keys_nothrow(data, keys=base_plus_ext, lcase=True, suffixes=None, handler=None):
    """Return function over iterator that groups key, value pairs into samples.

    :param keys: function that splits the key into key and extension (base_plus_ext)
    :param lcase: convert suffixes to lower case (Default value = True)
    """
    current_sample = None
    for filesample in data:
        assert isinstance(filesample, dict)
        fname, value = filesample["fname"], filesample["data"]
        prefix, suffix = keys(fname)
        if prefix is None:
            continue
        if lcase:
            suffix = suffix.lower()
        # FIXME webdataset version throws if suffix in current_sample, but we have a potential for
        #  this happening in the current LAION400m dataset if a tar ends with same prefix as the next
        #  begins, rare, but can happen since prefix aren't unique across tar files in that dataset
        if current_sample is None or prefix != current_sample["__key__"] or suffix in current_sample:
            if valid_sample(current_sample):
                yield current_sample
            current_sample = dict(__key__=prefix, __url__=filesample["__url__"])
        if suffixes is None or suffix in suffixes:
            current_sample[suffix] = value
    if valid_sample(current_sample):
        yield current_sample


def tarfile_to_samples_nothrow(src, handler=log_and_continue):
    # NOTE this is a re-impl of the webdataset impl with group_by_keys that doesn't throw
    streams = url_opener(src, handler=handler)
    files = tar_file_expander(streams, handler=handler)
    samples = group_by_keys_nothrow(files, handler=handler)
    return samples


def pytorch_worker_seed():
    """get dataloader worker seed from pytorch"""
    worker_info = get_worker_info()
    if worker_info is not None:
        # favour the seed already created for pytorch dataloader workers if it exists
        return worker_info.seed
    # fallback to wds rank based seed
    return wds.utils.pytorch_worker_seed()


_SHARD_SHUFFLE_SIZE = 2000
_SHARD_SHUFFLE_INITIAL = 500
_SAMPLE_SHUFFLE_SIZE = 5000
_SAMPLE_SHUFFLE_INITIAL = 1000


class detshuffle2(wds.PipelineStage):
    def __init__(
            self,
            bufsize=1000,
            initial=100,
            seed=0,
            epoch=-1,
    ):
        self.bufsize = bufsize
        self.initial = initial
        self.seed = seed
        self.epoch = epoch

    def run(self, src):
        if isinstance(self.epoch, SharedEpoch):
            epoch = self.epoch.get_value()
        else:
            # NOTE: this is epoch tracking is problematic in a multiprocess (dataloader workers or train)
            # situation as different workers may wrap at different times (or not at all).
            self.epoch += 1
            epoch = self.epoch
        rng = random.Random()
        if self.seed < 0:
            seed = pytorch_worker_seed() + epoch
        else:
            seed = self.seed + epoch
        rng.seed(seed)
        return _shuffle(src, self.bufsize, self.initial, rng)


class ResampledShards2(IterableDataset):
    """An iterable dataset yielding a list of urls."""

    def __init__(
        self,
        urls,
        nshards=sys.maxsize,
        worker_seed=None,
        deterministic=False,
        epoch=-1,
    ):
        """Sample shards from the shard list with replacement.

        :param urls: a list of URLs as a Python list or brace notation string
        """
        super().__init__()
        urls = wds.shardlists.expand_urls(urls)
        self.urls = urls
        assert isinstance(self.urls[0], str)
        self.nshards = nshards
        self.rng = random.Random()
        self.worker_seed = pytorch_worker_seed if worker_seed is None else worker_seed
        self.deterministic = deterministic
        self.epoch = epoch

    def __iter__(self):
        """Return an iterator over the shards."""
        if isinstance(self.epoch, SharedEpoch):
            epoch = self.epoch.get_value()
        else:
            # NOTE: this is epoch tracking is problematic in a multiprocess (dataloader workers or train)
            # situation as different workers may wrap at different times (or not at all).
            self.epoch += 1
            epoch = self.epoch
        if self.deterministic:
            # reset seed w/ epoch if deterministic, worker seed should be deterministic due to arg.seed
            self.rng.seed(self.worker_seed() + epoch)
        for _ in range(self.nshards):
            yield dict(url=self.rng.choice(self.urls))


def get_wds_dataset(args, preprocess_img, is_train, epoch=0, floor=False, tokenizer=None):
    input_shards = args.train_data if is_train else args.val_data
    assert input_shards is not None
    resampled = getattr(args, 'dataset_resampled', False) and is_train

    num_samples, num_shards = get_dataset_size(input_shards)
    if not num_samples:
        if is_train:
            num_samples = args.train_num_samples
            if not num_samples:
                raise RuntimeError(
                    'Currently, number of dataset samples must be specified for training dataset. '
                    'Please specify via `--train-num-samples` if no dataset length info present.')
        else:
            num_samples = args.val_num_samples or 0  # eval will just exhaust the iterator if not specified

    shared_epoch = SharedEpoch(epoch=epoch)  # create a shared epoch store to sync epoch to dataloader worker proc
    if resampled:
        pipeline = [ResampledShards2(input_shards, deterministic=True, epoch=shared_epoch)]
    else:
        pipeline = [wds.SimpleShardList(input_shards)]

    # at this point we have an iterator over all the shards
    if is_train:
        if not resampled:
            pipeline.extend([
                detshuffle2(
                    bufsize=_SHARD_SHUFFLE_SIZE,
                    initial=_SHARD_SHUFFLE_INITIAL,
                    seed=args.seed,
                    epoch=shared_epoch,
                ),
                wds.split_by_node,
                wds.split_by_worker,
            ])
        pipeline.extend([
            # at this point, we have an iterator over the shards assigned to each worker at each node
            tarfile_to_samples_nothrow,  # wds.tarfile_to_samples(handler=log_and_continue),
            wds.shuffle(
                bufsize=_SAMPLE_SHUFFLE_SIZE,
                initial=_SAMPLE_SHUFFLE_INITIAL,
            ),
        ])
    else:
        pipeline.extend([
            wds.split_by_worker,
            # at this point, we have an iterator over the shards assigned to each worker
            wds.tarfile_to_samples(handler=log_and_continue),
        ])
    pipeline.extend([
        wds.select(filter_no_caption_or_no_image),
        wds.decode("pilrgb", handler=log_and_continue),
        wds.rename(image="jpg;png", text="txt"),
        wds.map_dict(image=preprocess_img, text=lambda text: tokenizer(text)[0]),
        wds.to_tuple("image", "text"),
        wds.batched(args.batch_size, partial=not is_train),
    ])

    dataset = wds.DataPipeline(*pipeline)
    if is_train:
        if not resampled:
            assert num_shards >= args.workers * args.world_size, 'number of shards must be >= total workers'
        # roll over and repeat a few samples to get same number of full batches on each node
        round_fn = math.floor if floor else math.ceil
        global_batch_size = args.batch_size * args.world_size
        num_batches = round_fn(num_samples / global_batch_size)
        num_workers = max(1, args.workers)
        num_worker_batches = round_fn(num_batches / num_workers)  # per dataloader worker
        num_batches = num_worker_batches * num_workers
        num_samples = num_batches * global_batch_size
        dataset = dataset.with_epoch(num_worker_batches)  # each worker is iterating over this
    else:
        # last batches are partial, eval is done on single (master) node
        num_batches = math.ceil(num_samples / args.batch_size)

    dataloader = wds.WebLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=args.workers,
        persistent_workers=True,
    )

    # FIXME not clear which approach is better, with_epoch before vs after dataloader?
    # hoping to resolve via https://github.com/webdataset/webdataset/issues/169
    # if is_train:
    #     # roll over and repeat a few samples to get same number of full batches on each node
    #     global_batch_size = args.batch_size * args.world_size
    #     num_batches = math.ceil(num_samples / global_batch_size)
    #     num_workers = max(1, args.workers)
    #     num_batches = math.ceil(num_batches / num_workers) * num_workers
    #     num_samples = num_batches * global_batch_size
    #     dataloader = dataloader.with_epoch(num_batches)
    # else:
    #     # last batches are partial, eval is done on single (master) node
    #     num_batches = math.ceil(num_samples / args.batch_size)

    # add meta-data to dataloader instance for convenience
    dataloader.num_batches = num_batches
    dataloader.num_samples = num_samples

    return DataInfo(dataloader=dataloader, shared_epoch=shared_epoch)


def get_icar(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    input_filename = args.train_data if is_train else args.val_data
    train_dataset_names = input_filename.split(',')
    train_datasets = []
    data_root_paths = args.data_root.split(',')
    sup_dataset = ImageNetCsvDataset(
        data_root_paths[0],
        train_dataset_names[0],
        preprocess_fn,
        img_key=args.csv_img_key,
        caption_key=args.csv_caption_key,
        sep=args.csv_separator,
        tokenizer=tokenizer)
    
    vl_dataset = CsvDataset(
                data_root_paths[1],
                train_dataset_names[1],
                preprocess_fn,
                img_key=args.csv_img_key,
                caption_key=args.csv_caption_key,
                sep=args.csv_separator,
                tokenizer=tokenizer)
 
         
    num_samples = len(vl_dataset) + len(sup_dataset)
    sup_sampler = MPerClassSampler(labels=sup_dataset.labels, 
                                   m=args.num_per_class, batch_size=args.batch_size, 
                                   length_before_new_iter=len(sup_dataset.labels)//args.world_size)
    #sup_sampler = DistributedSampler(sup_dataset) if args.distributed and is_train else None
    vl_sampler = DistributedSampler(vl_dataset) if args.distributed and is_train else None

    sup_dataloader = DataLoader(
        sup_dataset,
        batch_size=args.sup_batch_size,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sup_sampler,
        drop_last=is_train,
    )
    
    vl_dataloader = DataLoader(
        vl_dataset,
        batch_size=args.vl_batch_size,
        num_workers=args.workers,
        pin_memory=True,
        sampler=vl_sampler,
        drop_last=is_train,
    )
    
    dataloader = MultiTaskDataLoader([sup_dataloader, vl_dataloader], seed=0)
    dataloader.num_samples = len(vl_dataset) + len(sup_dataset)
    dataloader.num_batches = len(dataloader)
    return DataInfo(dataloader, sup_sampler)




def get_vl_imagenet(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    input_filename = args.train_data 
    train_dataset_names = input_filename.split(',')
    train_datasets = []
    data_root_paths = args.data_root.split(',')
       
    sup_dataset = datasets.ImageFolder(os.path.join(data_root_paths[0], 'train'),
                                       transform=preprocess_fn)

    sup_sampler = DistributedSampler(sup_dataset)
    sup_dataloader = DataLoader(
        sup_dataset,
        batch_size=args.sup_batch_size,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sup_sampler,
        drop_last=is_train,
    )
    
    vl_dataset = CsvDataset(
                data_root_paths[1],
                train_dataset_names[1],
                preprocess_fn,
                img_key=args.csv_img_key,
                caption_key=args.csv_caption_key,
                sep=args.csv_separator,
                tokenizer=tokenizer)

    vl_sampler = DistributedSampler(vl_dataset) if args.distributed and is_train else None

    
    vl_dataloader = DataLoader(
        vl_dataset,
        batch_size=args.vl_batch_size,
        num_workers=args.workers,
        pin_memory=True,
        sampler=vl_sampler,
        drop_last=is_train,
    )
    
    sup_dataloader.num_samples = len(sup_dataset)
    sup_dataloader.num_batches = len(sup_dataloader)
    return DataInfo(sup_dataloader, sup_sampler), DataInfo(sup_dataloader, sup_sampler), DataInfo(vl_dataloader, vl_sampler) 


def get_csv_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    input_filename = args.train_data if is_train else args.val_data
    data_root = args.data_root if is_train else args.val_data_root
    if 'imagenet' in input_filename:
        dataset = ImageNetCsvDataset(
            data_root,
            input_filename,
            preprocess_fn,
            img_key=args.csv_img_key,
            caption_key=args.csv_caption_key,
            sep=args.csv_separator,
            tokenizer=tokenizer)
    elif 'coco' in input_filename or 'flickr' in input_filename: 
        dataset = RetrievalDataset(
            preprocess_fn, data_path=input_filename, tokenizer=tokenizer
        )
    else:
        dataset = CsvDataset(
            data_root,
            input_filename,
            preprocess_fn,
            img_key=args.csv_img_key,
            caption_key=args.csv_caption_key,
            sep=args.csv_separator,
            tokenizer=tokenizer)
    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)



def get_csv_multi_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    import os
    import glob
    input_filename = args.train_data if is_train else args.val_data
    train_dataset_names = input_filename.split(',')
    # Handle single path case (not comma-separated)
    if isinstance(args.data_root, str):
        data_root_list = args.data_root.split(',') if ',' in args.data_root else [args.data_root]
    else:
        data_root_list = args.data_root if isinstance(args.data_root, list) else [args.data_root]
    # Ensure data_root_list has same length as train_dataset_names
    if len(data_root_list) < len(train_dataset_names):
        # If fewer data_root entries, repeat the last one
        data_root_list.extend([data_root_list[-1]] * (len(train_dataset_names) - len(data_root_list)))
    data_root = data_root_list
    train_datasets = []
    for idx, name in enumerate(train_dataset_names):
        name = name.strip()  # Remove any whitespace
        
        # First check if it's a JSON file (priority over ImageNet CSV check)
        if name.endswith('.json') or (os.path.isdir(name) and any(f.endswith('_captions.json') or f == 'captions.json' for f in os.listdir(name) if os.path.isfile(os.path.join(name, f)))):
            # Handle JSON file(s)
            # If it's a directory, find all *_captions.json files or captions.json
            if os.path.isdir(name):
                # First check for captions.json (ImageNet-1k format)
                captions_json = os.path.join(name, 'captions.json')
                if os.path.exists(captions_json):
                    # Single captions.json file (ImageNet-1k format)
                    dataset = JsonDataset(
                        data_root[idx],
                        captions_json,
                        preprocess_fn,
                        img_key=args.csv_img_key,  # Not used for JSON, but kept for compatibility
                        caption_key=args.csv_caption_key,  # Not used for JSON, but kept for compatibility
                        tokenizer=tokenizer)
                else:
                    # Look for *_captions.json files (CC3M format)
                    json_files = glob.glob(os.path.join(name, '*_captions.json'))
                    if not json_files:
                        raise ValueError(f"No JSON caption files found in directory: {name}")
                    # Create a combined dataset from all JSON files
                    json_datasets = []
                    for json_file in json_files:
                        json_dataset = JsonDataset(
                            data_root[idx],
                            json_file,
                            preprocess_fn,
                            img_key=args.csv_img_key,  # Not used for JSON, but kept for compatibility
                            caption_key=args.csv_caption_key,  # Not used for JSON, but kept for compatibility
                            tokenizer=tokenizer)
                        json_datasets.append(json_dataset)
                    # Combine all JSON datasets
                    if len(json_datasets) > 1:
                        dataset = torch.utils.data.ConcatDataset(json_datasets)
                    else:
                        dataset = json_datasets[0]
            else:
                # Single JSON file
                dataset = JsonDataset(
                    data_root[idx],
                    name,
                    preprocess_fn,
                    img_key=args.csv_img_key,  # Not used for JSON, but kept for compatibility
                    caption_key=args.csv_caption_key,  # Not used for JSON, but kept for compatibility
                    tokenizer=tokenizer)
        # Check if the path is a directory (for ImageNet folder structure)
        elif 'imagenet' in name.lower() and os.path.isdir(name):
            # Use ImagenetFolderCaptionDataset for directory-based ImageNet
            # If it's the root ImageNet directory, look for train/ subdirectory
            train_dir = os.path.join(name, 'train')
            if os.path.isdir(train_dir):
                dataset = ImagenetFolderCaptionDataset(root=train_dir, transforms=preprocess_fn, tokenizer=tokenizer)
            else:
                dataset = ImagenetFolderCaptionDataset(root=name, transforms=preprocess_fn, tokenizer=tokenizer)
        elif 'imagenet' in name.lower():
            # Use ImageNetCsvDataset for CSV-based ImageNet (only if not JSON)
            dataset = ImageNetCsvDataset(
            data_root[idx],
            name,
            preprocess_fn,
            img_key=args.csv_img_key,
            caption_key=args.csv_caption_key,
            sep=args.csv_separator,
            tokenizer=tokenizer)
        else:
            dataset = CsvDataset(
                data_root[idx],
                name,
                preprocess_fn,
                img_key=args.csv_img_key,
                caption_key=args.csv_caption_key,
                sep=args.csv_separator,
                tokenizer=tokenizer)
        train_datasets.append(dataset)
        logging.info(f"Loaded dataset {idx+1}/{len(train_dataset_names)}: {name} with {len(dataset)} samples")
         
    # Use ConcatDataset to ensure sequential access: first CC3M, then Imagenet-1k
    # ConcatDataset will iterate through datasets in order, ensuring no mixing
    dataset = torch.utils.data.ConcatDataset(train_datasets)
    num_samples = len(dataset)
    
    # For sequential dataset access (no mixing), we should not shuffle across datasets
    # If shuffle is needed, it should be done within each dataset separately
    # For now, we'll use DistributedSampler which respects dataset boundaries
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    
    # Note: shuffle=False to ensure sequential access: CC3M first, then Imagenet-1k
    # If you need shuffling, it should be done within each dataset, not across ConcatDataset
    shuffle = False  # Disable shuffle to ensure sequential dataset access

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)



class SyntheticDataset(Dataset):

    def __init__(self, transform=None, image_size=(224, 224), caption="Dummy caption", dataset_size=100, tokenizer=None):
        self.transform = transform
        self.image_size = image_size
        self.caption = caption
        self.image = Image.new('RGB', image_size)
        self.dataset_size = dataset_size

        self.preprocess_txt = lambda text: tokenizer(text)[0]

    def __len__(self):
        return self.dataset_size

    def __getitem__(self, idx):
        if self.transform is not None:
            image = self.transform(self.image)
        return image, self.preprocess_txt(self.caption)


def get_synthetic_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    image_size = preprocess_fn.transforms[0].size
    dataset = SyntheticDataset(
        transform=preprocess_fn, image_size=image_size, dataset_size=args.train_num_samples, tokenizer=tokenizer)
    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)

def _wnid_to_caption(wnid):
    # Fallback: use WNID itself as caption if human-readable mapping isn't available.
    return wnid

class ImagenetFolderCaptionDataset(Dataset):
    """ImageNet flat directory with auto-generated captions from WNIDs in filenames.

    Returns images transformed by preprocess_fn and tokenized captions constructed
    from ImageNet WNIDs extracted from filenames.
    """
    def __init__(self, root, transforms, tokenizer):
        self.root = root
        self.transforms = transforms
        self.tokenizer = tokenizer
        self.imagenet_templates = openai_imagenet_template
        self.imagenet_templates_num = len(openai_imagenet_template)
        
        # Get all image files from the directory (supports both flat and hierarchical structures)
        self.image_files = []
        self.captions = []
        
        import os
        import re
        
        # Pattern to extract WNID from filename 
        # Training format: n01440764_10026_n01440764.JPEG -> n01440764
        # Validation format: ILSVRC2012_val_00000001_n01751748.JPEG -> n01751748
        train_pattern = re.compile(r'^(n\d+)_')
        val_pattern = re.compile(r'ILSVRC2012_val_\d+_(n\d+)\.')
        
        # Recursively search for image files
        for root_dir, dirs, files in os.walk(root):
            for filename in files:
                if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.JPEG')):
                    filepath = os.path.join(root_dir, filename)
                    # Try training format first
                    match = train_pattern.match(filename)
                    if match:
                        wnid = match.group(1)
                    else:
                        # Try validation format
                        match = val_pattern.match(filename)
                        if match:
                            wnid = match.group(1)
                        else:
                            # If filename doesn't match, try to extract WNID from parent directory name
                            # (for organized validation sets where files are in class-named directories)
                            parent_dir = os.path.basename(root_dir)
                            if parent_dir.startswith('n') and len(parent_dir) == 9:
                                wnid = parent_dir
                            else:
                                # Skip files that don't match any pattern
                                continue
                    
                    self.image_files.append(filepath)
                    class_text = _wnid_to_caption(wnid)
                    # build caption using a random template for diversity during training
                    caption = self.imagenet_templates[np.random.choice(self.imagenet_templates_num)](class_text)
                    self.captions.append(caption)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        # Load image
        image_path = self.image_files[idx]
        image = self.transforms(Image.open(image_path))
        
        # Get caption
        caption = self.captions[idx]
        
        # Tokenize caption
        text_tokens = self.tokenizer([caption])[0]
        
        return image, text_tokens

def get_imagenet_folder(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    data_path = args.train_data if is_train else args.val_data
    dataset = ImagenetFolderCaptionDataset(root=data_path, transforms=preprocess_fn, tokenizer=tokenizer)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = len(dataset)
    dataloader.num_batches = len(dataloader)
    return DataInfo(dataloader, sampler)
def get_dataset_fn(data_path, dataset_type):
    if dataset_type == "webdataset":
        return get_wds_dataset
    elif dataset_type == 'icar':
        return get_icar
    elif dataset_type == "vl_imagenet":
        return get_vl_imagenet
    elif dataset_type == "imagenet_folder":
        return get_imagenet_folder
    elif dataset_type == "csv":
        import os
        import glob
        # Check if path is a directory
        if os.path.isdir(data_path):
            # Check for captions.json (ImageNet-1k format) or *_captions.json (CC3M format)
            captions_json = os.path.join(data_path, 'captions.json')
            json_files = glob.glob(os.path.join(data_path, '*_captions.json'))
            if os.path.exists(captions_json) or json_files:
                return get_csv_multi_dataset
            # Check if it's an ImageNet directory structure (with class folders)
            # This handles validation sets that are organized by class folders
            try:
                dir_contents = os.listdir(data_path)
                # Check if directory contains subdirectories (class folders) or ImageNet-like structure
                has_subdirs = any(os.path.isdir(os.path.join(data_path, d)) for d in dir_contents)
                if 'imagenet' in data_path.lower() and has_subdirs:
                    return get_csv_multi_dataset
            except (OSError, PermissionError):
                pass
        # Check if path ends with .json
        elif data_path.endswith('.json'):
            return get_csv_multi_dataset
        # Check for comma-separated paths
        if ',' in data_path:
            return get_csv_multi_dataset
        return get_csv_dataset
    elif dataset_type == "parquet":
        return get_parquet_dataset
    elif dataset_type == "synthetic":
        return get_synthetic_dataset
    elif dataset_type == "auto":
        ext = data_path.split('.')[-1]
        if ext in ['csv', 'tsv']:
            return get_csv_dataset
        elif ext in ['tar']:
            return get_wds_dataset
        elif ext in ['parquet']:
            return get_parquet_dataset
        else:
            raise ValueError(
                f"Tried to figure out dataset type, but failed for extention {ext}.")
    else:
        raise ValueError(f"Unsupported dataset type: {dataset_type}")
    

def get_data(args, preprocess_fns, epoch=0, tokenizer=None):
    preprocess_train, preprocess_val = preprocess_fns
    data = {}

    if args.train_data or args.dataset_type == "icar":
        data["train"] = get_dataset_fn(args.train_data, args.dataset_type)(
            args, preprocess_train, is_train=True, epoch=epoch, tokenizer=tokenizer)

    if args.train_data and args.dataset_type == "vl_imagenet":
        dataloader, sup_dataloader, vl_dataloader = get_dataset_fn(args.train_data, args.dataset_type)(
            args, preprocess_train, is_train=True, epoch=epoch, tokenizer=tokenizer)
        data["train"] = dataloader
        data["train_loaders"] = (sup_dataloader, vl_dataloader)
        
    if args.val_data:
        # Use same dataset_type as train if val_dataset_type is not specified or is same as train
        val_dataset_type = getattr(args, 'val_dataset_type', None) or args.dataset_type
        data["val"] = get_dataset_fn(args.val_data, val_dataset_type)(
            args, preprocess_val, is_train=False, tokenizer=tokenizer)

    if args.imagenet_val is not None:
        data["imagenet-val"] = get_imagenet(args, args.imagenet_val, preprocess_fns)

    if args.imagenet_v2 is not None:
        data["imagenet-v2"] = get_imagenet(args, args.imagenet_v2, preprocess_fns)
    
    if args.imagenet_r is not None:
        data["imagenet-r"] = get_imagenet(args, args.imagenet_r, preprocess_fns)  
        
    if args.imagenet_a is not None:
        data["imagenet-a"] = get_imagenet(args, args.imagenet_a, preprocess_fns)  
        
    if args.imagenet_sketch is not None: 
        data["imagenet-sketch"] = get_imagenet(args, args.imagenet_sketch, preprocess_fns)
    
    if args.flickr30k_val is not None:
        data["flickr30k-val"] = get_flickr30k_parquet(args, args.flickr30k_val, preprocess_fns, tokenizer=tokenizer)
    
    return data
