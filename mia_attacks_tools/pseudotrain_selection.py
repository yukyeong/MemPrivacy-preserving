import torch
import torch.nn as nn
import numpy as np
import argparse
import random
import time
import os
import copy

import open_clip
from open_clip import tokenizer, tokenize
from data import get_data, get_data_val
from text_preprocessing import text_preprocessing
from data_loader_adapter import get_mscoco_dataloader, get_imagenet_sketch_dataloader
from tqdm import tqdm

def select_pseudotrain(args, target_model, selected_nt_txt, selected_nt_url, dataloader, train_threshold, preprocess_train, preprocess_val, device, length):
    """
    Select pseudo-member samples from MSCOCO2017 and ImageNet-Sketch-Embed datasets.
    These samples should not overlap with CC3M training set.
    
    Args:
        args: Arguments object containing dataset paths
        target_model: Target model to extract features
        selected_nt_txt: List of non-member text samples
        selected_nt_url: List of non-member URLs
        dataloader: Dataloader for member dataset (CC3M)
        train_threshold: Threshold for selecting pseudo-members
        preprocess_train: Training preprocessing function
        preprocess_val: Validation preprocessing function
        device: Device to run on
        length: Number of pseudo-member samples to collect
        
    Returns:
        Tuple of (selected_t_txt, selected_t_url, selected_t_cs_lst_tar, selected_t_feat_lst_tar, true_train, pseudo_train)
    """
    selected_t_txt = []  # to save the train text information to exclude those data in evaluation section
    selected_t_url = []  # to save the train url information to exclude those data in evaluation section
    selected_t_cs_lst_tar = []
    selected_t_feat_lst_tar = []
    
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
    
    # First, collect true members from CC3M dataloader
    true_train = 0
    if dataloader is not None:
        start_time = time.time()
        cnt_train = 0
        pbar = tqdm(dataloader, desc="Collecting true members from CC3M", leave=True)
        for i, batch in enumerate(pbar):
            # Handle different batch formats
            # WebDataset format: (image, text, json) where text is string and json is dict
            if isinstance(batch, (list, tuple)) and len(batch) >= 3:
                images_batch, texts_batch, metadata_batch = batch[0], batch[1], batch[2]
            else:
                # Debug: log batch format if unexpected
                if i < 3:
                    print(f"  Debug CC3M batch {i+1}: unexpected format - type={type(batch)}, len={len(batch) if isinstance(batch, (list, tuple)) else 'N/A'}")
                continue
            
            # Debug: log first batch info
            if i == 0:
                print(f"  Debug CC3M first batch: images_batch shape={images_batch.shape if hasattr(images_batch, 'shape') else type(images_batch)}, "
                      f"texts_batch type={type(texts_batch)}, len={len(texts_batch) if isinstance(texts_batch, (list, tuple)) else 'N/A'}, "
                      f"metadata_batch type={type(metadata_batch)}, len={len(metadata_batch) if isinstance(metadata_batch, (list, tuple)) else 'N/A'}")
            
            # Get text and URL from batch
            # WebDataset format: texts_batch is list of strings, metadata_batch is list of dicts
            # Ensure metadata_batch is a list
            if not isinstance(metadata_batch, (list, tuple)):
                if isinstance(metadata_batch, dict):
                    metadata_batch = [metadata_batch] * len(images_batch)
                else:
                    metadata_batch = [{}] * len(images_batch)
            
            # Ensure texts_batch is a list
            # For CC3M WebDataset: texts_batch should contain the captions from add_cc3m_caption
            if isinstance(texts_batch, torch.Tensor):
                # Texts are tokenized, get original from metadata
                train_text = [text_preprocessing(str(d.get('caption', ''))) if isinstance(d, dict) else '' for d in metadata_batch]
            elif isinstance(texts_batch, (list, tuple)):
                train_text = [text_preprocessing(str(q)) if q else '' for q in texts_batch]
            else:
                train_text = [text_preprocessing(str(d.get('caption', ''))) if isinstance(d, dict) else '' for d in metadata_batch]
            
            # Debug: Check if texts are empty (first batch only)
            if i == 0:
                non_empty_texts = sum(1 for t in train_text if t and t.strip())
                print(f"  DEBUG CC3M: Non-empty texts in first batch: {non_empty_texts}/{len(train_text)}")
                if non_empty_texts == 0:
                    print(f"  WARNING: All texts are empty in first batch! Check caption loading.")
                    print(f"  Sample texts_batch (first 3): {texts_batch[:3] if isinstance(texts_batch, (list, tuple)) and len(texts_batch) > 0 else 'N/A'}")
            
            # Ensure train_text has same length as images_batch
            if len(train_text) != len(images_batch):
                if len(train_text) == 0:
                    # If no text, use empty strings
                    train_text = [''] * len(images_batch)
                elif len(train_text) < len(images_batch):
                    # Pad with empty strings
                    train_text.extend([''] * (len(images_batch) - len(train_text)))
                else:
                    # Truncate to match
                    train_text = train_text[:len(images_batch)]
            
            # Use filename from metadata as identifier (not URL) - directly from JSON file
            # For MSCOCO: use filename (from JSON file_name); for ImageNet-Sketch: use filepath
            # For CC3M WebDataset: use url from metadata (which is the __url__ field)
            train_url = []  # Actually stores identifier (filename or filepath), not URL
            for idx, d in enumerate(metadata_batch):
                if isinstance(d, dict):
                    # For MSCOCO: use filename as identifier (from JSON file_name field)
                    if 'filename' in d:
                        identifier = str(d['filename'])  # Use filename from JSON (file_name)
                    # For ImageNet-Sketch: use filepath
                    elif 'filepath' in d:
                        identifier = str(d['filepath'])
                    # For CC3M WebDataset: use url (__url__ field) or __key__
                    elif '__url__' in d:
                        identifier = str(d['__url__'])
                    elif '__key__' in d:
                        identifier = str(d['__key__'])
                    # Fallback: use image_id if filename not available (for backward compatibility)
                    elif 'image_id' in d:
                        identifier = str(d['image_id'])
                    # Last fallback: use url (file path) if none available
                    else:
                        identifier = d.get('url', '') or d.get('image_path', '') or f'cc3m_{idx}'
                    train_url.append(identifier)
                else:
                    train_url.append(str(d) if d else f'cc3m_{idx}')
            
            # Ensure train_url has same length as images_batch
            if len(train_url) != len(images_batch):
                if len(train_url) < len(images_batch):
                    train_url.extend([f'cc3m_{i}' for i in range(len(train_url), len(images_batch))])
                else:
                    train_url = train_url[:len(images_batch)]
            
            # Exclude overlaps with non-members
            common = np.intersect1d(np.array(train_text), np.array(selected_nt_txt))
            x_ind = np.where(np.isin(np.array(train_text), common))[0]
            common_2 = np.intersect1d(np.array(train_url), np.array(selected_nt_url))
            x_ind_2nd = np.where(np.isin(np.array(train_url), common_2))[0]
            combined_x_ind = np.union1d(x_ind, x_ind_2nd)
            
            if len(combined_x_ind) > 0:
                selected_ind = np.setdiff1d(np.arange(len(images_batch)), combined_x_ind)
            else:
                selected_ind = np.arange(len(images_batch))
            
            if len(selected_ind) == 0:
                pbar.set_postfix({'collected': len(selected_t_txt), 'target': length})
                continue
            
            images = images_batch[selected_ind]
            # Tokenize texts for model input
            texts_for_model = tokenize([str(t) for t in np.array(train_text)[selected_ind]])
            cnt_train += len(images)
            
            images = images.to(device)
            texts_for_model = texts_for_model.to(device)
            
            with torch.no_grad(), torch.amp.autocast('cuda'):
                image_features2, text_features2, logit_scale2 = target_model(images, texts_for_model)
            cs_2 = torch.diagonal(image_features2 @ text_features2.T)
            
            # Debug: Log threshold and cosine similarity stats
            if i == 0:
                print(f"  DEBUG CC3M: train_threshold = {train_threshold}")
                print(f"  DEBUG CC3M: cs_2 stats: min={cs_2.min().item():.4f}, max={cs_2.max().item():.4f}, "
                      f"mean={cs_2.mean().item():.4f}, median={cs_2.median().item():.4f}")
                print(f"  DEBUG CC3M: samples above threshold: {(cs_2 >= train_threshold).sum().item()}/{len(cs_2)}")
            
            # Batch-wise approach: select samples above threshold
            train_ind = torch.where(cs_2 >= train_threshold)[0]
            train_ind = train_ind.detach().cpu()
            
            if len(train_ind) == 0 and i < 3:
                print(f"  WARNING CC3M batch {i}: No samples passed threshold {train_threshold} "
                      f"(cs_2 range: [{cs_2.min().item():.4f}, {cs_2.max().item():.4f}])")
            
            if len(train_ind) > 0:
                # Fix: train_ind is indices in the selected batch (images_selected)
                # selected_ind maps from original batch to selected batch
                # We need to map train_ind back to original batch indices
                train_ind_np = train_ind.numpy()
                # Ensure train_ind_np indices are within bounds of selected_ind
                valid_train_ind = train_ind_np[train_ind_np < len(selected_ind)]
                if len(valid_train_ind) > 0:
                    # Map back to original batch indices
                    original_batch_indices = selected_ind[valid_train_ind]
                    # Ensure indices are within bounds
                    valid_orig_indices = original_batch_indices[original_batch_indices < len(train_text)]
                    valid_orig_indices = valid_orig_indices[valid_orig_indices < len(train_url)]
                    if len(valid_orig_indices) > 0:
                        selected_t_txt.extend(np.array(train_text)[valid_orig_indices])
                        selected_t_url.extend(np.array(train_url)[valid_orig_indices])
                        # Use corresponding feature indices
                        feature_indices = valid_train_ind[:len(valid_orig_indices)]
                        selected_t_cs_lst_tar.extend(cs_2[feature_indices].detach().cpu().numpy())
                        selected_t_feat_lst_tar.extend(torch.cat([image_features2, text_features2], dim=1)[feature_indices].detach().cpu())
            
            pbar.set_postfix({'collected': len(selected_t_txt), 'target': length, 'true_members': len(selected_t_txt)})
            
            if cnt_train >= length:
                break
        
        true_train = len(selected_t_cs_lst_tar)
        print(f"Collected {true_train} true member samples from CC3M")
        if true_train == 0:
            print(f"  WARNING: No true member samples collected from CC3M!")
            print(f"  Check: 1) CC3M data loading, 2) Caption matching, 3) Threshold {train_threshold} too high")
    
    ################################################## 
    ## Pseudo-member data from CC3M validation set (non-overlapping with CC3M training set)
    start_time = time.time()
    
    cc3m_val_dir = getattr(args, 'val_data_train_0', None)
    remaining_length = length - len(selected_t_txt)
    
    print(f"DEBUG: CC3M validation dir: {cc3m_val_dir}, exists: {os.path.exists(cc3m_val_dir) if cc3m_val_dir else False}, remaining_length: {remaining_length}")
    
    if cc3m_val_dir and os.path.exists(cc3m_val_dir) and remaining_length > 0:
        print(f"Loading pseudo-members from CC3M validation set: {cc3m_val_dir}")
        print(f"DEBUG: train_threshold = {train_threshold}")
        # Use CC3M validation set as pseudo-members (non-overlapping with training set)
        # Create a temporary args object for CC3M validation set
        cc3m_val_args = copy.deepcopy(args)
        cc3m_val_args.val_data = cc3m_val_dir
        cc3m_val_args.batch_size = min(getattr(args, 'batch_size', 32), 16)  # Limit to 16 to prevent OOM
        
        # Load CC3M validation set using get_data_val
        # get_data_val() expects a tuple (preprocess_train, preprocess_val)
        # For validation set, we use preprocess_val for both
        try:
            cc3m_val_data = get_data_val(cc3m_val_args, (preprocess_val, preprocess_val))
            # get_data_val returns a DataInfo object, not a dictionary
            if cc3m_val_data and hasattr(cc3m_val_data, 'dataloader'):
                cc3m_val_loader = cc3m_val_data.dataloader
                
                cnt_pseudo = 0
                pbar = tqdm(cc3m_val_loader, desc="Processing CC3M validation pseudo-members", leave=True)
                for i, batch in enumerate(pbar):
                    if isinstance(batch, (list, tuple)) and len(batch) >= 3:
                        images, texts, metadata = batch[0], batch[1], batch[2]
                    else:
                        continue
                    
                    # Get text and URL - handle different formats
                    if isinstance(texts, torch.Tensor):
                        train_text = [text_preprocessing(str(d.get('caption', ''))) if isinstance(d, dict) else '' for d in metadata]
                    elif isinstance(texts, (list, tuple)):
                        train_text = [text_preprocessing(str(q)) if q else '' for q in texts]
                    else:
                        train_text = [text_preprocessing(str(d.get('caption', ''))) if isinstance(d, dict) else '' for d in metadata]
                    
                    # Use __url__ or __key__ as identifier for CC3M validation set
                    train_url = []
                    for idx, d in enumerate(metadata):
                        if isinstance(d, dict):
                            if '__url__' in d:
                                identifier = str(d['__url__'])
                            elif '__key__' in d:
                                identifier = str(d['__key__'])
                            else:
                                identifier = d.get('url', '') or d.get('image_path', '') or f'cc3m_val_{idx}'
                            train_url.append(identifier)
                        else:
                            train_url.append(str(d) if d else f'cc3m_val_{idx}')
                    
                    # Exclude overlaps: with CC3M training set, with selected non-members, and with already selected members
                    combined_x_ind = np.array([], dtype=np.int64)
                    
                    # Check overlap with CC3M training set
                    if cc3m_commonset is not None:
                        common = np.intersect1d(np.array(train_text), cc3m_commonset)
                        x_ind = np.where(np.isin(np.array(train_text), common))[0]
                        combined_x_ind = np.union1d(combined_x_ind, x_ind)
                    if cc3m_url_commonset is not None:
                        common_2 = np.intersect1d(np.array(train_url), cc3m_url_commonset)
                        x_ind_2nd = np.where(np.isin(np.array(train_url), common_2))[0]
                        combined_x_ind = np.union1d(combined_x_ind, x_ind_2nd)
                    
                    # Check overlap with selected non-members
                    if len(selected_nt_txt) > 0:
                        common3 = np.intersect1d(np.array(train_text), np.array(selected_nt_txt))
                        x_ind_3rd = np.where(np.isin(np.array(train_text), common3))[0]
                        combined_x_ind = np.union1d(combined_x_ind, x_ind_3rd)
                    if len(selected_nt_url) > 0:
                        common4 = np.intersect1d(np.array(train_url), np.array(selected_nt_url))
                        x_ind_4th = np.where(np.isin(np.array(train_url), common4))[0]
                        combined_x_ind = np.union1d(combined_x_ind, x_ind_4th)
                    
                    # Check overlap with already selected members
                    if len(selected_t_txt) > 0:
                        common5 = np.intersect1d(np.array(train_text), np.array(selected_t_txt))
                        x_ind_5th = np.where(np.isin(np.array(train_text), common5))[0]
                        combined_x_ind = np.union1d(combined_x_ind, x_ind_5th)
                    if len(selected_t_url) > 0:
                        common6 = np.intersect1d(np.array(train_url), np.array(selected_t_url))
                        x_ind_6th = np.where(np.isin(np.array(train_url), common6))[0]
                        combined_x_ind = np.union1d(combined_x_ind, x_ind_6th)
                    
                    if len(combined_x_ind) > 0:
                        selected_ind = np.setdiff1d(np.arange(len(images)), combined_x_ind)
                    else:
                        selected_ind = np.arange(len(images))
                    
                    if len(selected_ind) == 0:
                        pbar.set_postfix({'collected': len(selected_t_txt) - true_train, 'target': remaining_length, 'total': len(selected_t_txt)})
                        continue
                        
                    images_selected = images[selected_ind]
                    texts_selected = tokenize([str(t) for t in np.array(train_text)[selected_ind]])
                    cnt_pseudo += len(images_selected)
                    
                    images_selected = images_selected.to(device)
                    texts_selected = texts_selected.to(device)
                    
                    with torch.no_grad(), torch.amp.autocast('cuda'):
                        image_features2, text_features2, logit_scale2 = target_model(images_selected, texts_selected)
                    cs_2 = torch.diagonal(image_features2 @ text_features2.T)
                    
                    # Select samples above threshold
                    train_ind = torch.where(cs_2 >= train_threshold)[0]
                    train_ind = train_ind.detach().cpu()
                    
                    # Debug: Log threshold and cosine similarity stats for CC3M validation set
                    if i == 0:
                        print(f"  DEBUG CC3M validation: train_threshold = {train_threshold}")
                        print(f"  DEBUG CC3M validation: cs_2 stats: min={cs_2.min().item():.4f}, max={cs_2.max().item():.4f}, "
                              f"mean={cs_2.mean().item():.4f}, median={cs_2.median().item():.4f}")
                        print(f"  DEBUG CC3M validation: samples above threshold: {len(train_ind)}/{len(cs_2)}")
                    
                    if len(train_ind) == 0 and i < 3:
                        print(f"  WARNING CC3M validation batch {i}: No samples passed threshold {train_threshold} "
                              f"(cs_2 range: [{cs_2.min().item():.4f}, {cs_2.max().item():.4f}])")
                    
                    if len(train_ind) > 0:
                        train_ind_np = train_ind.numpy()
                        valid_train_ind = train_ind_np[train_ind_np < len(selected_ind)]
                        if len(valid_train_ind) > 0:
                            original_batch_indices = selected_ind[valid_train_ind]
                            valid_orig_indices = original_batch_indices[original_batch_indices < len(train_text)]
                            valid_orig_indices = valid_orig_indices[valid_orig_indices < len(train_url)]
                            if len(valid_orig_indices) > 0:
                                selected_t_txt.extend(np.array(train_text)[valid_orig_indices])
                                selected_t_url.extend(np.array(train_url)[valid_orig_indices])
                                feature_indices = valid_train_ind[:len(valid_orig_indices)]
                                selected_t_cs_lst_tar.extend(cs_2[feature_indices].detach().cpu().numpy())
                                selected_t_feat_lst_tar.extend(torch.cat([image_features2, text_features2], dim=1)[feature_indices].detach().cpu())
                    
                    del image_features2, text_features2, cs_2, images_selected, texts_selected
                    torch.cuda.empty_cache()
                    
                    pbar.set_postfix({'collected': len(selected_t_txt) - true_train, 'target': remaining_length, 'total': len(selected_t_txt)})
                    
                    if len(selected_t_txt) >= length:
                        break
                
                print(f"Collected {len(selected_t_txt) - true_train} pseudo-member samples from CC3M validation set")
        except Exception as e:
            print(f"Warning: Failed to load CC3M validation set: {e}")
            import traceback
            traceback.print_exc()
    
    ################################################## 
    ## Pseudo-member data from MSCOCO2017 validation set (non-overlapping with CC3M)
    start_time = time.time()
    
    mscoco_images_dir = getattr(args, 'val_data_train_1', None) or getattr(args, 'nonmember_mscoco', None)
    mscoco_captions_file = getattr(args, 'pseudo_member_mscoco_captions', None) or getattr(args, 'nonmember_mscoco_captions', None)
    
    remaining_length = length - len(selected_t_txt)
    print(f"DEBUG: MSCOCO images_dir: {mscoco_images_dir}, captions_file: {mscoco_captions_file}")
    print(f"DEBUG: MSCOCO exists - images_dir: {os.path.exists(mscoco_images_dir) if mscoco_images_dir else False}, captions_file: {os.path.exists(mscoco_captions_file) if mscoco_captions_file else False}, remaining_length: {remaining_length}")
    
    if mscoco_images_dir and mscoco_captions_file and os.path.exists(mscoco_images_dir) and os.path.exists(mscoco_captions_file) and remaining_length > 0:
        print(f"Loading pseudo-members from MSCOCO2017 validation set: {mscoco_images_dir}")
        print(f"DEBUG: Using captions file: {mscoco_captions_file}")
        print(f"DEBUG: train_threshold = {train_threshold}")
        # Use smaller batch size to avoid GPU memory issues
        pseudo_batch_size = min(getattr(args, 'batch_size', 32), 16)  # Limit to 16 to prevent OOM
        # Set max_samples to None to load all available samples (MSCOCO val has ~5000 samples)
        # This avoids the warning about requesting more samples than available
        mscoco_loader = get_mscoco_dataloader(
            mscoco_images_dir,
            mscoco_captions_file,
            preprocess_val,
            batch_size=pseudo_batch_size,
            num_workers=0,  # Use single process to avoid slow startup
            shuffle=False,
            max_samples=None  # Load all available samples to account for filtering and threshold
        )
        
        cnt_pseudo = 0
        pbar = tqdm(mscoco_loader, desc="Processing MSCOCO2017 pseudo-members", leave=True)
        for i, batch in enumerate(pbar):
            if isinstance(batch, (list, tuple)) and len(batch) >= 3:
                images, texts, metadata = batch[0], batch[1], batch[2]
            else:
                continue
            
            # Get text and URL - handle different formats
            if isinstance(texts, torch.Tensor):
                # Texts are tokenized, get original from metadata
                train_text = [text_preprocessing(str(d.get('caption', ''))) if isinstance(d, dict) else '' for d in metadata]
            elif isinstance(texts, (list, tuple)):
                train_text = [text_preprocessing(str(q)) for q in texts]
            else:
                train_text = [text_preprocessing(str(d.get('caption', ''))) if isinstance(d, dict) else '' for d in metadata]
            
            # Use filename from metadata as identifier (not URL) - directly from JSON file
            # For MSCOCO: use filename (from JSON file_name); for ImageNet-Sketch: use filepath
            train_url = []  # Actually stores identifier (filename or filepath), not URL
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
                    train_url.append(identifier)
                else:
                    train_url.append(str(d))
            
            # Exclude overlaps: with CC3M, with selected non-members, and with already selected members
            combined_x_ind = np.array([], dtype=np.int64)
            
            # Check overlap with CC3M
            if cc3m_commonset is not None:
                common = np.intersect1d(np.array(train_text), cc3m_commonset)
                x_ind = np.where(np.isin(np.array(train_text), common))[0]
                combined_x_ind = np.union1d(combined_x_ind, x_ind)
            if cc3m_url_commonset is not None:
                common_2 = np.intersect1d(np.array(train_url), cc3m_url_commonset)
                x_ind_2nd = np.where(np.isin(np.array(train_url), common_2))[0]
                combined_x_ind = np.union1d(combined_x_ind, x_ind_2nd)
            
            # Check overlap with selected non-members
            if len(selected_nt_txt) > 0:
                common3 = np.intersect1d(np.array(train_text), np.array(selected_nt_txt))
                x_ind_3rd = np.where(np.isin(np.array(train_text), common3))[0]
                combined_x_ind = np.union1d(combined_x_ind, x_ind_3rd)
            
            if len(selected_nt_url) > 0:
                common4 = np.intersect1d(np.array(train_url), np.array(selected_nt_url))
                x_ind_4th = np.where(np.isin(np.array(train_url), common4))[0]
                combined_x_ind = np.union1d(combined_x_ind, x_ind_4th)
            
            # Check overlap with already selected members
            if len(selected_t_txt) > 0:
                common5 = np.intersect1d(np.array(train_text), np.array(selected_t_txt))
                x_ind_5th = np.where(np.isin(np.array(train_text), common5))[0]
                combined_x_ind = np.union1d(combined_x_ind, x_ind_5th)
            
            if len(selected_t_url) > 0:
                common6 = np.intersect1d(np.array(train_url), np.array(selected_t_url))
                x_ind_6th = np.where(np.isin(np.array(train_url), common6))[0]
                combined_x_ind = np.union1d(combined_x_ind, x_ind_6th)
            
            if len(combined_x_ind) > 0:
                selected_ind = np.setdiff1d(np.arange(len(images)), combined_x_ind)
            else:
                selected_ind = np.arange(len(images))
            
            if len(selected_ind) == 0:
                pbar.set_postfix({'collected': len(selected_t_txt) - true_train, 'target': remaining_length, 'total': len(selected_t_txt)})
                continue
                
            images_selected = images[selected_ind]
            texts_selected = tokenize([str(t) for t in np.array(train_text)[selected_ind]])
            cnt_pseudo += len(images_selected)
            
            images_selected = images_selected.to(device)
            texts_selected = texts_selected.to(device)
            
            with torch.no_grad(), torch.amp.autocast('cuda'):
                image_features2, text_features2, logit_scale2 = target_model(images_selected, texts_selected)
            cs_2 = torch.diagonal(image_features2 @ text_features2.T)
            
            # Select samples above threshold
            train_ind = torch.where(cs_2 >= train_threshold)[0]
            train_ind = train_ind.detach().cpu()
            
            # Debug: Log threshold and cosine similarity stats for MSCOCO2017 validation set
            if i == 0:
                print(f"  DEBUG MSCOCO2017 validation: train_threshold = {train_threshold}")
                print(f"  DEBUG MSCOCO2017 validation: cs_2 stats: min={cs_2.min().item():.4f}, max={cs_2.max().item():.4f}, "
                      f"mean={cs_2.mean().item():.4f}, median={cs_2.median().item():.4f}")
                print(f"  DEBUG MSCOCO2017 validation: samples above threshold: {len(train_ind)}/{len(cs_2)}")
            
            if len(train_ind) == 0 and i < 3:
                print(f"  WARNING MSCOCO2017 validation batch {i}: No samples passed threshold {train_threshold} "
                      f"(cs_2 range: [{cs_2.min().item():.4f}, {cs_2.max().item():.4f}])")
            
            if len(train_ind) > 0:
                # Fix: train_ind is indices in the selected batch (images_selected)
                # selected_ind maps from original batch to selected batch
                # We need to map train_ind back to original batch indices
                train_ind_np = train_ind.numpy()
                # Ensure train_ind_np indices are within bounds of selected_ind
                valid_train_ind = train_ind_np[train_ind_np < len(selected_ind)]
                if len(valid_train_ind) > 0:
                    # Map back to original batch indices
                    original_batch_indices = selected_ind[valid_train_ind]
                    # Ensure indices are within bounds
                    valid_orig_indices = original_batch_indices[original_batch_indices < len(train_text)]
                    valid_orig_indices = valid_orig_indices[valid_orig_indices < len(train_url)]
                    if len(valid_orig_indices) > 0:
                        selected_t_txt.extend(np.array(train_text)[valid_orig_indices])
                        selected_t_url.extend(np.array(train_url)[valid_orig_indices])
                        # Use corresponding feature indices
                        feature_indices = valid_train_ind[:len(valid_orig_indices)]
                        selected_t_cs_lst_tar.extend(cs_2[feature_indices].detach().cpu().numpy())
                        selected_t_feat_lst_tar.extend(torch.cat([image_features2, text_features2], dim=1)[feature_indices].detach().cpu())
            
            # Clear GPU cache to prevent memory issues
            del image_features2, text_features2, cs_2, images_selected, texts_selected
            torch.cuda.empty_cache()
            
            pbar.set_postfix({'collected': len(selected_t_txt) - true_train, 'target': remaining_length, 'total': len(selected_t_txt)})
            
            if len(selected_t_txt) >= length:
                break
        
        print(f"Collected {len(selected_t_txt) - true_train} pseudo-member samples from MSCOCO2017")
    
    ################################################## 
    ## Pseudo-member data from ImageNet-Sketch-Embed (non-overlapping with CC3M)
    start_time = time.time()
    
    imagenet_sketch_file = getattr(args, 'val_data_train_2', None) or getattr(args, 'nonmember_imagenet_sketch', None)
    # Note: val_data_train_2 should point to val_images.parquet for validation set
    
    remaining_length = length - len(selected_t_txt)
    print(f"DEBUG: ImageNet-Sketch file: {imagenet_sketch_file}, exists: {os.path.exists(imagenet_sketch_file) if imagenet_sketch_file else False}, remaining_length: {remaining_length}")
    
    if imagenet_sketch_file and os.path.exists(imagenet_sketch_file) and remaining_length > 0:
        print(f"Loading pseudo-members from ImageNet-Sketch-Embed validation set: {imagenet_sketch_file}")
        print(f"DEBUG: train_threshold = {train_threshold}")
        # Use smaller batch size to avoid GPU memory issues
        pseudo_batch_size = min(getattr(args, 'batch_size', 32), 16)  # Limit to 16 to prevent OOM
        # Set max_samples to None to load all available samples
        # This avoids the warning about requesting more samples than available
        imagenet_sketch_loader = get_imagenet_sketch_dataloader(
            imagenet_sketch_file,
            preprocess_val,
            batch_size=pseudo_batch_size,
            num_workers=0,  # Use single process to avoid slow startup
            shuffle=False,
            max_samples=None  # Load all available samples to account for filtering and threshold
        )
        
        cnt_pseudo = 0
        pbar = tqdm(imagenet_sketch_loader, desc="Processing ImageNet-Sketch-Embed pseudo-members", leave=True)
        for i, batch in enumerate(pbar):
            if isinstance(batch, (list, tuple)) and len(batch) >= 3:
                images, texts, metadata = batch[0], batch[1], batch[2]
            else:
                continue
            
            # Get text and URL - handle different formats
            if isinstance(texts, torch.Tensor):
                # Texts are tokenized, get original from metadata
                train_text = [text_preprocessing(str(d.get('caption', ''))) if isinstance(d, dict) else '' for d in metadata]
            elif isinstance(texts, (list, tuple)):
                train_text = [text_preprocessing(str(q)) for q in texts]
            else:
                train_text = [text_preprocessing(str(d.get('caption', ''))) if isinstance(d, dict) else '' for d in metadata]
            
            # Use filename from metadata as identifier (not URL) - directly from JSON file
            # For MSCOCO: use filename (from JSON file_name); for ImageNet-Sketch: use filepath
            train_url = []  # Actually stores identifier (filename or filepath), not URL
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
                    train_url.append(identifier)
                else:
                    train_url.append(str(d))
            
            # Exclude overlaps: with CC3M, with selected non-members, and with already selected members
            combined_x_ind = np.array([], dtype=np.int64)
            
            # Check overlap with CC3M
            if cc3m_commonset is not None:
                common = np.intersect1d(np.array(train_text), cc3m_commonset)
                x_ind = np.where(np.isin(np.array(train_text), common))[0]
                combined_x_ind = np.union1d(combined_x_ind, x_ind)
            if cc3m_url_commonset is not None:
                common_2 = np.intersect1d(np.array(train_url), cc3m_url_commonset)
                x_ind_2nd = np.where(np.isin(np.array(train_url), common_2))[0]
                combined_x_ind = np.union1d(combined_x_ind, x_ind_2nd)
            
            # Check overlap with selected non-members
            if len(selected_nt_txt) > 0:
                common3 = np.intersect1d(np.array(train_text), np.array(selected_nt_txt))
                x_ind_3rd = np.where(np.isin(np.array(train_text), common3))[0]
                combined_x_ind = np.union1d(combined_x_ind, x_ind_3rd)
            
            if len(selected_nt_url) > 0:
                common4 = np.intersect1d(np.array(train_url), np.array(selected_nt_url))
                x_ind_4th = np.where(np.isin(np.array(train_url), common4))[0]
                combined_x_ind = np.union1d(combined_x_ind, x_ind_4th)
            
            # Check overlap with already selected members
            if len(selected_t_txt) > 0:
                common5 = np.intersect1d(np.array(train_text), np.array(selected_t_txt))
                x_ind_5th = np.where(np.isin(np.array(train_text), common5))[0]
                combined_x_ind = np.union1d(combined_x_ind, x_ind_5th)
            
            if len(selected_t_url) > 0:
                common6 = np.intersect1d(np.array(train_url), np.array(selected_t_url))
                x_ind_6th = np.where(np.isin(np.array(train_url), common6))[0]
                combined_x_ind = np.union1d(combined_x_ind, x_ind_6th)
            
            if len(combined_x_ind) > 0:
                selected_ind = np.setdiff1d(np.arange(len(images)), combined_x_ind)
            else:
                selected_ind = np.arange(len(images))
            
            if len(selected_ind) == 0:
                pbar.set_postfix({'collected': len(selected_t_txt) - true_train, 'target': remaining_length, 'total': len(selected_t_txt)})
                continue
                
            images_selected = images[selected_ind]
            texts_selected = tokenize([str(t) for t in np.array(train_text)[selected_ind]])
            cnt_pseudo += len(images_selected)
            
            images_selected = images_selected.to(device)
            texts_selected = texts_selected.to(device)
            
            with torch.no_grad(), torch.amp.autocast('cuda'):
                image_features2, text_features2, logit_scale2 = target_model(images_selected, texts_selected)
            cs_2 = torch.diagonal(image_features2 @ text_features2.T)
            
            # Select samples above threshold
            train_ind = torch.where(cs_2 >= train_threshold)[0]
            train_ind = train_ind.detach().cpu()
            
            # Debug: Log threshold and cosine similarity stats for ImageNet-Sketch-Embed validation set
            if i == 0:
                print(f"  DEBUG ImageNet-Sketch-Embed validation: train_threshold = {train_threshold}")
                print(f"  DEBUG ImageNet-Sketch-Embed validation: cs_2 stats: min={cs_2.min().item():.4f}, max={cs_2.max().item():.4f}, "
                      f"mean={cs_2.mean().item():.4f}, median={cs_2.median().item():.4f}")
                print(f"  DEBUG ImageNet-Sketch-Embed validation: samples above threshold: {len(train_ind)}/{len(cs_2)}")
            
            if len(train_ind) == 0 and i < 3:
                print(f"  WARNING ImageNet-Sketch-Embed validation batch {i}: No samples passed threshold {train_threshold} "
                      f"(cs_2 range: [{cs_2.min().item():.4f}, {cs_2.max().item():.4f}])")
            
            if len(train_ind) > 0:
                # Fix: train_ind is indices in the selected batch (images_selected)
                # selected_ind maps from original batch to selected batch
                # We need to map train_ind back to original batch indices
                train_ind_np = train_ind.numpy()
                # Ensure train_ind_np indices are within bounds of selected_ind
                valid_train_ind = train_ind_np[train_ind_np < len(selected_ind)]
                if len(valid_train_ind) > 0:
                    # Map back to original batch indices
                    original_batch_indices = selected_ind[valid_train_ind]
                    # Ensure indices are within bounds
                    valid_orig_indices = original_batch_indices[original_batch_indices < len(train_text)]
                    valid_orig_indices = valid_orig_indices[valid_orig_indices < len(train_url)]
                    if len(valid_orig_indices) > 0:
                        selected_t_txt.extend(np.array(train_text)[valid_orig_indices])
                        selected_t_url.extend(np.array(train_url)[valid_orig_indices])
                        # Use corresponding feature indices
                        feature_indices = valid_train_ind[:len(valid_orig_indices)]
                        selected_t_cs_lst_tar.extend(cs_2[feature_indices].detach().cpu().numpy())
                        selected_t_feat_lst_tar.extend(torch.cat([image_features2, text_features2], dim=1)[feature_indices].detach().cpu())
            
            # Clear GPU cache to prevent memory issues
            del image_features2, text_features2, cs_2, images_selected, texts_selected
            torch.cuda.empty_cache()
            
            pbar.set_postfix({'collected': len(selected_t_txt) - true_train, 'target': remaining_length, 'total': len(selected_t_txt)})
            
            if len(selected_t_txt) >= length:
                break
        
        print(f"Collected {len(selected_t_txt) - true_train} pseudo-member samples from ImageNet-Sketch-Embed")
    
    pseudo_train = len(selected_t_cs_lst_tar) - true_train
    print(f"Total pseudo-member samples: {pseudo_train}, Total member samples: {len(selected_t_cs_lst_tar)}")
    
    return selected_t_txt, selected_t_url, selected_t_cs_lst_tar, selected_t_feat_lst_tar, true_train, pseudo_train
