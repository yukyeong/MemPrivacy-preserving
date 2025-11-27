import torch
import torch.nn as nn
import numpy as np
import argparse
import random
import time
import os

import open_clip
from open_clip import tokenizer, tokenize
from data import get_data, get_data_val
from text_preprocessing import text_preprocessing
from data_loader_adapter import get_mscoco_dataloader, get_imagenet_sketch_dataloader, get_flickr8k_sketch_dataloader
from tqdm import tqdm

def select_nontrain(args, target_model, preprocess_train, preprocess_val, device, length):
    """
    Select non-member samples from MSCOCO2017 and Flickr8k_sketch datasets.
    
    Args:
        args: Arguments object containing dataset paths
        target_model: Target model to extract features
        preprocess_train: Training preprocessing function
        preprocess_val: Validation preprocessing function
        device: Device to run on
        length: Number of non-member samples to collect
        
    Returns:
        Tuple of (selected_nt_txt, selected_nt_url, selected_nt_cs_lst_tar, selected_nt_feat_lst_tar)
    """
    selected_nt_txt = []
    selected_nt_url = []
    selected_nt_cs_lst_tar = []
    selected_nt_feat_lst_tar = []
    
    # Load CC3M common set for overlap checking (if available)
    cc3m_commonset = None
    cc3m_url_commonset = None
    try:
        commonset_path = os.path.join(os.path.dirname(__file__), 'CC3M_LAION_commonset.npy')
        if os.path.exists(commonset_path):
            cc3m_commonset = np.load(commonset_path)
            url_commonset_path = os.path.join(os.path.dirname(__file__), 'CC3M_LAION_url_commonset.npy')
            if os.path.exists(url_commonset_path):
                cc3m_url_commonset = np.load(url_commonset_path)
    except Exception as e:
        print(f"Warning: Could not load CC3M common set: {e}")
    
    ##################################################    
    ### Non-member data from MSCOCO2017
    start_time = time.time()
    
    # Check if MSCOCO2017 paths are provided
    mscoco_images_dir = getattr(args, 'val_data_nontrain_1', None) or getattr(args, 'nonmember_mscoco', None)
    mscoco_captions_file = getattr(args, 'nonmember_mscoco_captions', None)
    
    if mscoco_images_dir and mscoco_captions_file and os.path.exists(mscoco_images_dir) and os.path.exists(mscoco_captions_file):
        print(f"Loading MSCOCO2017 from {mscoco_images_dir}")
        # Split target samples between MSCOCO and ImageNet-Sketch
        # If length is specified, use it; otherwise collect as many as possible
        target_mscoco_samples = length // 2 if length > 0 else 1000
        if target_mscoco_samples == 0:
            target_mscoco_samples = 1000  # Default minimum
        # Use smaller batch size to avoid GPU memory issues (10000 is too large)
        nt_batch_size = min(getattr(args, 'nt_batch_size', 10000), 32)  # Limit to 32 to prevent OOM
        mscoco_loader = get_mscoco_dataloader(
            mscoco_images_dir,
            mscoco_captions_file,
            preprocess_val,
            batch_size=nt_batch_size,
            num_workers=0,  # Use single process to avoid slow startup
            shuffle=False,
            max_samples=target_mscoco_samples * 20  # Load more to account for filtering
        )
        
        cnt_nontrain = 0
        pbar = tqdm(mscoco_loader, desc="Processing MSCOCO2017", leave=True)
        for i, batch in enumerate(pbar):
            # Handle different batch formats
            if isinstance(batch, (list, tuple)) and len(batch) >= 3:
                images, texts, metadata = batch[0], batch[1], batch[2]
            else:
                continue
            
            # Get actual batch size
            batch_size = len(images)
            
            # Texts should be strings (captions), not tokenized
            # Get captions from texts or metadata
            if isinstance(texts, torch.Tensor):
                # If texts are tokenized, get original captions from metadata
                non_train_text = [text_preprocessing(str(d.get('caption', ''))) if isinstance(d, dict) else '' for d in metadata]
            elif isinstance(texts, (list, tuple)):
                # Texts are strings (captions)
                non_train_text = [text_preprocessing(str(q)) for q in texts]
            else:
                # Fallback: try to get from metadata
                non_train_text = [text_preprocessing(str(d.get('caption', ''))) if isinstance(d, dict) else '' for d in metadata]
            
            # Use filename from metadata as identifier (not URL) - directly from JSON file
            # For MSCOCO: use filename (from JSON file_name); for ImageNet-Sketch: use filepath
            non_train_url = []  # Actually stores identifier (filename or filepath), not URL
            for d in metadata:
                if isinstance(d, dict):
                    # For MSCOCO: use filename as identifier (from JSON file_name field)
                    if 'filename' in d:
                        identifier = str(d['filename'])  # Use filename from JSON (file_name)
                    # For ImageNet-Sketch: use filepath
                    elif 'filepath' in d:
                        identifier = str(d['filepath'])
                    # Fallback: use image_id if filename not available (for backward compatibility)
                    elif 'image_id' in d:
                        identifier = str(d['image_id'])
                    # Last fallback: use url (file path) if none available
                    else:
                        identifier = d.get('url', '') or d.get('image_path', '') or str(d)
                    non_train_url.append(identifier)
                else:
                    non_train_url.append(str(d))
            
            # Ensure all arrays have the same length as batch size (critical fix)
            actual_length = min(batch_size, len(non_train_text), len(non_train_url), len(metadata))
            non_train_text = non_train_text[:actual_length]
            non_train_url = non_train_url[:actual_length]
            images = images[:actual_length]
            metadata = metadata[:actual_length] if isinstance(metadata, (list, tuple)) else metadata
            
            # Update batch_size to actual length
            batch_size = actual_length
            
            # Check overlap with CC3M if available
            combined_x_ind = np.array([], dtype=np.int64)
            if cc3m_commonset is not None and len(non_train_text) > 0:
                common = np.intersect1d(np.array(non_train_text), cc3m_commonset)
                x_ind = np.where(np.isin(np.array(non_train_text), common))[0]
                combined_x_ind = x_ind
            if cc3m_url_commonset is not None and len(non_train_url) > 0:
                common_2 = np.intersect1d(np.array(non_train_url), cc3m_url_commonset)
                x_ind_2nd = np.where(np.isin(np.array(non_train_url), common_2))[0]
                combined_x_ind = np.union1d(combined_x_ind, x_ind_2nd)
            
            # Sample 5% of the batch, but ensure indices are within bounds
            # According to mia_attacks, we should sample from non-member data
            # Fix: ensure at least 1 sample when batch_size is small
            if len(non_train_text) > 0 and batch_size > 0:
                # Calculate 5% but ensure at least 1 sample for small batches
                # For very small batches (batch_size < 20), use at least 1 sample
                if batch_size < 20:
                    sample_percentage = 1  # At least 1 sample for small batches
                else:
                    sample_percentage = max(1, int(batch_size * 0.05))  # At least 1 sample
                max_sample = min(sample_percentage, batch_size, len(non_train_text), len(non_train_url))
                if max_sample > 0:
                    # Sample from valid range only
                    valid_indices = np.arange(min(batch_size, len(non_train_text), len(non_train_url)))
                    if len(valid_indices) > 0:
                        # Sample more to account for filtering by combined_x_ind
                        sample_size = min(max_sample * 2, len(valid_indices))  # Sample 2x to account for filtering
                        sampled_ind = np.random.choice(valid_indices, 
                                                      min(sample_size, len(valid_indices)), 
                                                      replace=False)
                        # Remove common samples with CC3M
                        selected_ind = np.setdiff1d(sampled_ind, combined_x_ind)
                        # Ensure all indices are within bounds for all arrays
                        selected_ind = selected_ind[selected_ind < batch_size]
                        selected_ind = selected_ind[selected_ind < len(non_train_text)]
                        selected_ind = selected_ind[selected_ind < len(non_train_url)]
                        # Limit to max_sample after filtering
                        if len(selected_ind) > max_sample:
                            selected_ind = np.random.choice(selected_ind, max_sample, replace=False)
                    else:
                        selected_ind = np.array([], dtype=np.int64)
                else:
                    selected_ind = np.array([], dtype=np.int64)
            else:
                selected_ind = np.array([], dtype=np.int64)
            
            # Debug: log if selected_ind is empty
            if len(selected_ind) == 0 and i < 3:  # Only log first 3 batches
                print(f"  Debug batch {i+1}: selected_ind empty - batch_size={batch_size}, len(non_train_text)={len(non_train_text)}, len(non_train_url)={len(non_train_url)}, max_sample={max_sample if 'max_sample' in locals() else 'N/A'}, combined_x_ind len={len(combined_x_ind) if 'combined_x_ind' in locals() else 'N/A'}")
            
            if len(selected_ind) == 0:
                pbar.set_postfix({'collected': cnt_nontrain, 'target': target_mscoco_samples})
                continue
                
            # Additional safety check: ensure selected_ind is valid
            max_valid_idx = min(batch_size, len(non_train_text), len(non_train_url), len(images))
            selected_ind = selected_ind[selected_ind < max_valid_idx]
            
            if len(selected_ind) == 0:
                pbar.set_postfix({'collected': cnt_nontrain, 'target': target_mscoco_samples})
                continue
                
            images_selected = images[selected_ind]
            texts_selected = tokenize([str(t) for t in np.array(non_train_text)[selected_ind]])
            # Don't increment cnt_nontrain here, do it after we successfully add samples
            
            images_selected = images_selected.to(device)
            texts_selected = texts_selected.to(device)
            
            with torch.no_grad(), torch.amp.autocast('cuda'):
                image_features2, text_features2, logit_scale2 = target_model(images_selected, texts_selected)
            cs_2 = torch.diagonal(image_features2 @ text_features2.T)
            
            # According to mia_attacks implementation, we should add all selected samples
            # selected_ind are indices in the original batch
            # images_selected = images[selected_ind], so features correspond directly to selected_ind
            # Feature index i corresponds to batch index selected_ind[i]
            num_features = len(cs_2)
            num_selected = len(selected_ind)
            
            # The features are already in the order of selected_ind, so we can use them directly
            if num_features > 0 and num_selected > 0:
                # Ensure we don't exceed bounds - use minimum of features and selected indices
                use_count = min(num_features, num_selected)
                
                # For each feature index, get the corresponding batch index
                # Feature index i -> batch index selected_ind[i]
                valid_batch_indices = []
                valid_feature_indices = []
                
                for feat_idx in range(use_count):
                    if feat_idx < len(selected_ind):
                        batch_idx = selected_ind[feat_idx]
                        # Check if batch_idx is valid for all arrays
                        if (batch_idx < len(non_train_url) and 
                            batch_idx < len(non_train_text) and 
                            batch_idx < len(images)):
                            valid_batch_indices.append(batch_idx)
                            valid_feature_indices.append(feat_idx)
                
                # Add all valid samples (no threshold filtering for non-members in mia_attacks)
                if len(valid_batch_indices) > 0 and len(valid_feature_indices) > 0:
                    # Ensure arrays are the same length
                    min_len = min(len(valid_batch_indices), len(valid_feature_indices), len(cs_2))
                    if min_len > 0:
                        selected_nt_url.extend([non_train_url[valid_batch_indices[i]] for i in range(min_len)])
                        selected_nt_txt.extend([non_train_text[valid_batch_indices[i]] for i in range(min_len)])
                        selected_nt_cs_lst_tar.extend(cs_2[valid_feature_indices[:min_len]].detach().cpu().numpy())
                        selected_nt_feat_lst_tar.extend(torch.cat([image_features2[valid_feature_indices[:min_len]], text_features2[valid_feature_indices[:min_len]]], dim=1).detach().cpu())
                        cnt_nontrain += min_len  # Update counter with actual added samples
                        # Debug: print first batch addition
                        if len(selected_nt_txt) == min_len:
                            print(f"  Debug: First batch - added {min_len} samples, selected_ind={selected_ind[:5] if len(selected_ind) > 0 else []}, valid_batch_indices={valid_batch_indices[:5] if len(valid_batch_indices) > 0 else []}")
            
            # Clear GPU cache to prevent memory issues
            del image_features2, text_features2, cs_2
            torch.cuda.empty_cache()
            
            pbar.set_postfix({'collected': cnt_nontrain, 'target': target_mscoco_samples})
            
            if cnt_nontrain >= target_mscoco_samples:
                break
        
        print(f"Collected {cnt_nontrain} non-member samples from MSCOCO2017")
    
    ################################################## 
    ## Non-member data from Flickr8k_sketch
    start_time = time.time()
    
    flickr8k_sketch_images_dir = getattr(args, 'val_data_nontrain_2_images', None) or getattr(args, 'nonmember_flickr8k_sketch_images', None)
    flickr8k_sketch_captions_file = getattr(args, 'val_data_nontrain_2_captions', None) or getattr(args, 'nonmember_flickr8k_sketch_captions', None)
    
    if flickr8k_sketch_images_dir and flickr8k_sketch_captions_file and os.path.exists(flickr8k_sketch_images_dir) and os.path.exists(flickr8k_sketch_captions_file):
        print(f"Loading Flickr8k_sketch from {flickr8k_sketch_images_dir}")
        remaining_length = length - len(selected_nt_txt)
        # Use smaller batch size to avoid GPU memory issues (10000 is too large)
        nt_batch_size = min(getattr(args, 'nt_batch_size', 10000), 32)  # Limit to 32 to prevent OOM
        flickr8k_sketch_loader = get_flickr8k_sketch_dataloader(
            flickr8k_sketch_images_dir,
            flickr8k_sketch_captions_file,
            preprocess_val,
            batch_size=nt_batch_size,
            num_workers=0,  # Use single process to avoid slow startup
            shuffle=False,
            max_samples=remaining_length * 20  # Load more to account for filtering
        )
        
        cnt_nontrain = 0
        pbar = tqdm(flickr8k_sketch_loader, desc="Processing Flickr8k_sketch", leave=True)
        for i, batch in enumerate(pbar):
            # Handle different batch formats
            if isinstance(batch, (list, tuple)) and len(batch) >= 3:
                images, texts, metadata = batch[0], batch[1], batch[2]
            else:
                continue
            
            # Get actual batch size
            batch_size = len(images)
            
            # Texts should be strings (captions), not tokenized
            # Get captions from texts or metadata
            if isinstance(texts, torch.Tensor):
                # If texts are tokenized, get original captions from metadata
                non_train_text = [text_preprocessing(str(d.get('caption', ''))) if isinstance(d, dict) else '' for d in metadata]
            elif isinstance(texts, (list, tuple)):
                # Texts are strings (captions)
                non_train_text = [text_preprocessing(str(q)) for q in texts]
            else:
                # Fallback: try to get from metadata
                non_train_text = [text_preprocessing(str(d.get('caption', ''))) if isinstance(d, dict) else '' for d in metadata]
            
            # Use filename from metadata as identifier (not URL) - directly from JSON file
            # For MSCOCO: use filename (from JSON file_name); for ImageNet-Sketch: use filepath
            non_train_url = []  # Actually stores identifier (filename or filepath), not URL
            for d in metadata:
                if isinstance(d, dict):
                    # For MSCOCO: use filename as identifier (from JSON file_name field)
                    if 'filename' in d:
                        identifier = str(d['filename'])  # Use filename from JSON (file_name)
                    # For ImageNet-Sketch: use filepath
                    elif 'filepath' in d:
                        identifier = str(d['filepath'])
                    # Fallback: use image_id if filename not available (for backward compatibility)
                    elif 'image_id' in d:
                        identifier = str(d['image_id'])
                    # Last fallback: use url (file path) if none available
                    else:
                        identifier = d.get('url', '') or d.get('image_path', '') or str(d)
                    non_train_url.append(identifier)
                else:
                    non_train_url.append(str(d))
            
            # Ensure all arrays have the same length as batch size (critical fix)
            actual_length = min(batch_size, len(non_train_text), len(non_train_url), len(metadata))
            non_train_text = non_train_text[:actual_length]
            non_train_url = non_train_url[:actual_length]
            images = images[:actual_length]
            metadata = metadata[:actual_length] if isinstance(metadata, (list, tuple)) else metadata
            
            # Update batch_size to actual length
            batch_size = actual_length
            
            # Check overlap with CC3M if available
            combined_x_ind = np.array([], dtype=np.int64)
            if cc3m_commonset is not None and len(non_train_text) > 0:
                common = np.intersect1d(np.array(non_train_text), cc3m_commonset)
                x_ind = np.where(np.isin(np.array(non_train_text), common))[0]
                combined_x_ind = x_ind
            if cc3m_url_commonset is not None and len(non_train_url) > 0:
                common_2 = np.intersect1d(np.array(non_train_url), cc3m_url_commonset)
                x_ind_2nd = np.where(np.isin(np.array(non_train_url), common_2))[0]
                combined_x_ind = np.union1d(combined_x_ind, x_ind_2nd)
            
            # Sample 5% of the batch, but ensure indices are within bounds
            # According to mia_attacks, we should sample from non-member data
            # Fix: ensure at least 1 sample when batch_size is small
            if len(non_train_text) > 0 and batch_size > 0:
                # Calculate 5% but ensure at least 1 sample for small batches
                # For very small batches (batch_size < 20), use at least 1 sample
                if batch_size < 20:
                    sample_percentage = 1  # At least 1 sample for small batches
                else:
                    sample_percentage = max(1, int(batch_size * 0.05))  # At least 1 sample
                max_sample = min(sample_percentage, batch_size, len(non_train_text), len(non_train_url))
                if max_sample > 0:
                    # Sample from valid range only
                    valid_indices = np.arange(min(batch_size, len(non_train_text), len(non_train_url)))
                    if len(valid_indices) > 0:
                        # Sample more to account for filtering by combined_x_ind
                        sample_size = min(max_sample * 2, len(valid_indices))  # Sample 2x to account for filtering
                        sampled_ind = np.random.choice(valid_indices, 
                                                      min(sample_size, len(valid_indices)), 
                                                      replace=False)
                        # Remove common samples with CC3M
                        selected_ind = np.setdiff1d(sampled_ind, combined_x_ind)
                        # Ensure all indices are within bounds for all arrays
                        selected_ind = selected_ind[selected_ind < batch_size]
                        selected_ind = selected_ind[selected_ind < len(non_train_text)]
                        selected_ind = selected_ind[selected_ind < len(non_train_url)]
                        # Limit to max_sample after filtering
                        if len(selected_ind) > max_sample:
                            selected_ind = np.random.choice(selected_ind, max_sample, replace=False)
                    else:
                        selected_ind = np.array([], dtype=np.int64)
                else:
                    selected_ind = np.array([], dtype=np.int64)
            else:
                selected_ind = np.array([], dtype=np.int64)
            
            # Debug: log if selected_ind is empty
            if len(selected_ind) == 0 and i < 3:  # Only log first 3 batches
                print(f"  Debug batch {i+1}: selected_ind empty - batch_size={batch_size}, len(non_train_text)={len(non_train_text)}, len(non_train_url)={len(non_train_url)}, max_sample={max_sample if 'max_sample' in locals() else 'N/A'}, combined_x_ind len={len(combined_x_ind) if 'combined_x_ind' in locals() else 'N/A'}")
            
            if len(selected_ind) == 0:
                pbar.set_postfix({'collected': cnt_nontrain, 'target': remaining_length})
                continue
                
            # Additional safety check: ensure selected_ind is valid
            max_valid_idx = min(batch_size, len(non_train_text), len(non_train_url), len(images))
            selected_ind = selected_ind[selected_ind < max_valid_idx]
            
            if len(selected_ind) == 0:
                pbar.set_postfix({'collected': cnt_nontrain, 'target': remaining_length})
                continue
                
            images_selected = images[selected_ind]
            texts_selected = tokenize([str(t) for t in np.array(non_train_text)[selected_ind]])
            # Don't increment cnt_nontrain here, do it after we successfully add samples
            
            images_selected = images_selected.to(device)
            texts_selected = texts_selected.to(device)
            
            with torch.no_grad(), torch.amp.autocast('cuda'):
                image_features2, text_features2, logit_scale2 = target_model(images_selected, texts_selected)
            cs_2 = torch.diagonal(image_features2 @ text_features2.T)
            
            # According to mia_attacks implementation, we should add all selected samples
            # selected_ind are indices in the original batch
            # images_selected = images[selected_ind], so features correspond directly to selected_ind
            # Feature index i corresponds to batch index selected_ind[i]
            num_features = len(cs_2)
            num_selected = len(selected_ind)
            
            # The features are already in the order of selected_ind, so we can use them directly
            if num_features > 0 and num_selected > 0:
                # Ensure we don't exceed bounds - use minimum of features and selected indices
                use_count = min(num_features, num_selected)
                
                # For each feature index, get the corresponding batch index
                # Feature index i -> batch index selected_ind[i]
                valid_batch_indices = []
                valid_feature_indices = []
                
                for feat_idx in range(use_count):
                    if feat_idx < len(selected_ind):
                        batch_idx = selected_ind[feat_idx]
                        # Check if batch_idx is valid for all arrays
                        if (batch_idx < len(non_train_url) and 
                            batch_idx < len(non_train_text) and 
                            batch_idx < len(images)):
                            valid_batch_indices.append(batch_idx)
                            valid_feature_indices.append(feat_idx)
                
                # Add all valid samples (no threshold filtering for non-members in mia_attacks)
                if len(valid_batch_indices) > 0 and len(valid_feature_indices) > 0:
                    # Ensure arrays are the same length
                    min_len = min(len(valid_batch_indices), len(valid_feature_indices), len(cs_2))
                    if min_len > 0:
                        selected_nt_url.extend([non_train_url[valid_batch_indices[i]] for i in range(min_len)])
                        selected_nt_txt.extend([non_train_text[valid_batch_indices[i]] for i in range(min_len)])
                        selected_nt_cs_lst_tar.extend(cs_2[valid_feature_indices[:min_len]].detach().cpu().numpy())
                        selected_nt_feat_lst_tar.extend(torch.cat([image_features2[valid_feature_indices[:min_len]], text_features2[valid_feature_indices[:min_len]]], dim=1).detach().cpu())
                        cnt_nontrain += min_len  # Update counter with actual added samples
                        # Debug: print first batch addition
                        if len(selected_nt_txt) == min_len:
                            print(f"  Debug: First batch - added {min_len} samples, selected_ind={selected_ind[:5] if len(selected_ind) > 0 else []}, valid_batch_indices={valid_batch_indices[:5] if len(valid_batch_indices) > 0 else []}")
            
            # Clear GPU cache to prevent memory issues
            del image_features2, text_features2, cs_2
            torch.cuda.empty_cache()
            
            pbar.set_postfix({'collected': cnt_nontrain, 'target': remaining_length})
            
            if cnt_nontrain >= remaining_length:
                break
        
        print(f"Collected {cnt_nontrain} non-member samples from Flickr8k_sketch")
    
    print(f"Total non-member samples collected: {len(selected_nt_txt)}")
    return selected_nt_txt, selected_nt_url, selected_nt_cs_lst_tar, selected_nt_feat_lst_tar
