import os
import sys
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import argparse
import random
import requests
from tqdm import tqdm
from torchvision.transforms import Normalize, Compose, RandomResizedCrop, InterpolationMode, ToTensor, Resize, CenterCrop, \
RandomRotation, RandomAffine, AugMix, GaussianBlur, RandomHorizontalFlip, RandomVerticalFlip, RandomAutocontrast, \
RandomAdjustSharpness, RandomPosterize, RandomResizedCrop, ColorJitter
from torch.utils.data import Dataset, TensorDataset, DataLoader
from typing import Optional, Sequence, Tuple
from PIL import Image

# Add mia_attacks to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Add project src to path to access model configs (must be before importing open_clip)
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src_path = os.path.join(project_root, 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from data import get_data, get_data_val
from data_loader_adapter import get_mscoco_dataloader
import util

# Import from project's open_clip module (prioritize project module over installed package)
# The project's open_clip has custom model configs
import importlib
if src_path in sys.path:
    # Try to import from project's src/open_clip first
    try:
        import open_clip as project_open_clip
        # Check if it's the project module (has get_model_config)
        if hasattr(project_open_clip, 'factory') and hasattr(project_open_clip.factory, 'get_model_config'):
            create_model_and_transforms = project_open_clip.create_model_and_transforms
            tokenize = project_open_clip.tokenize
            print("Using project's open_clip module")
        else:
            raise AttributeError("Not project module")
    except (ImportError, AttributeError):
        # Fallback to installed package
        import open_clip
        create_model_and_transforms = open_clip.create_model_and_transforms
        tokenize = open_clip.tokenize
        print("Using installed open_clip package")
else:
    # If src_path not in sys.path, use installed package
    import open_clip
    create_model_and_transforms = open_clip.create_model_and_transforms
    tokenize = open_clip.tokenize

# Optional import - trace_model may not be used
try:
    from open_clip import trace_model
except ImportError:
    trace_model = None

print("Loading params module...")
try:
    from params import *
    print("✓ params module loaded")
except Exception as e:
    print(f"✗ Error loading params module: {e}")
    import traceback
    traceback.print_exc()
    raise

print("Loading text_preprocessing module...")
try:
    from text_preprocessing import text_preprocessing
    print("✓ text_preprocessing module loaded")
except Exception as e:
    print(f"✗ Error loading text_preprocessing module: {e}")
    import traceback
    traceback.print_exc()
    raise

print("Loading nontrain_selection module...")
try:
    from nontrain_selection import *
    print("✓ nontrain_selection module loaded")
except Exception as e:
    print(f"✗ Error loading nontrain_selection module: {e}")
    import traceback
    traceback.print_exc()
    raise

print("Loading pseudotrain_selection module...")
try:
    from pseudotrain_selection import *
    print("✓ pseudotrain_selection module loaded")
except Exception as e:
    print(f"✗ Error loading pseudotrain_selection module: {e}")
    import traceback
    traceback.print_exc()
    raise

print("Loading train_attackmodel module...")
try:
    from train_attackmodel import train_attackmodel
    print("✓ train_attackmodel module loaded")
except Exception as e:
    print(f"✗ Error loading train_attackmodel module: {e}")
    import traceback
    traceback.print_exc()
    raise

print("All modules loaded successfully.")
from sklearn.model_selection import train_test_split
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix
import copy
from sklearn.metrics import roc_auc_score, roc_curve, auc
from sklearn import metrics
import sys
import os
# Add script/eval to path for mia_eval import
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'script', 'eval'))
from mia_eval import evaluate_mia_metrics, print_mia_metrics, evaluate_mia_from_predictions
from torch.utils.data import TensorDataset, DataLoader
from torchvision.transforms import RandomResizedCrop, RandomRotation, RandomAffine, ColorJitter 
import torch.nn as nn
import torchvision.transforms as T
import torch.nn.functional as F
from torch.autograd import Function

def seed_everything(seed=0):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
def sweep(score, x):
    """
    Compute a ROC curve and then return the FPR, TPR, AUC, and ACC.
    """
    fpr, tpr, _ = roc_curve(x, score)
    acc = np.max(1-(fpr+(1-tpr))/2)
    return fpr, tpr, auc(fpr, tpr), acc

def load_model_from_checkpoint(model_name: str, checkpoint_path: str, device: torch.device):
    """Load model from checkpoint file."""
    print(f"Loading model {model_name} from checkpoint: {checkpoint_path}")
    
    # Check if file exists and is not empty
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    
    file_size = os.path.getsize(checkpoint_path)
    if file_size == 0:
        # Check for alternative files with similar names
        checkpoint_dir = os.path.dirname(checkpoint_path)
        checkpoint_basename = os.path.basename(checkpoint_path)
        # Try to find similar files
        alternative_files = []
        if os.path.exists(checkpoint_dir):
            for f in os.listdir(checkpoint_dir):
                if f.endswith('.pt') and checkpoint_basename.split('_')[0] in f:
                    alt_path = os.path.join(checkpoint_dir, f)
                    alt_size = os.path.getsize(alt_path)
                    if alt_size > 0:
                        alternative_files.append((f, alt_size))
        
        error_msg = f"Checkpoint file is empty (0 bytes): {checkpoint_path}\n"
        error_msg += "This usually indicates the file was not fully written or was corrupted.\n"
        if alternative_files:
            error_msg += f"Found {len(alternative_files)} alternative file(s) in the same directory:\n"
            for alt_name, alt_size in alternative_files[:5]:  # Show up to 5 alternatives
                error_msg += f"  - {alt_name} ({alt_size / (1024*1024):.1f} MB)\n"
        raise ValueError(error_msg)
    
    # Warn if file seems too small (less than 1MB is suspicious for a model checkpoint)
    if file_size < 1024 * 1024:
        print(f"Warning: Checkpoint file is very small ({file_size} bytes), may be corrupted")
    
    checkpoint = None
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    except EOFError as e:
        raise EOFError(f"Checkpoint file appears to be corrupted or incomplete (EOFError): {checkpoint_path}. File size: {file_size} bytes. This may indicate the file was not fully written or was corrupted during transfer.")
    except Exception as e:
        print(f"Warning: Could not load checkpoint to inspect: {e}")
        checkpoint = None
    
    if checkpoint and isinstance(checkpoint, dict):
        if 'model_name' in checkpoint:
            model_name = checkpoint['model_name']
            print(f"Found model name in checkpoint: {model_name}")
        elif 'arch' in checkpoint:
            model_name = checkpoint['arch']
            print(f"Found arch in checkpoint: {model_name}")
        elif 'args' in checkpoint and hasattr(checkpoint['args'], 'model'):
            model_name = checkpoint['args'].model
            print(f"Found model name in checkpoint args: {model_name}")
    
    model = None
    preprocess_train = None
    preprocess_val = None
    
    # Extract base model name by removing training-related suffixes
    # Patterns like: _cc3m_12m_imagenet_ep16, _cc3m_12m_ep32, etc.
    base_model_name = model_name
    
    # Try to infer model architecture from checkpoint dimensions if available
    inferred_model_name = None
    inferred_text_dim = None
    if checkpoint and isinstance(checkpoint, dict):
        state_dict = checkpoint.get('state_dict', checkpoint.get('model', checkpoint.get('model_state_dict', checkpoint)))
        if state_dict and isinstance(state_dict, dict):
            # Check text encoder dimension first (to help identify mixed architectures)
            text_keys = [k for k in state_dict.keys() if 'transformer.resblocks.0.ln_1.weight' in k or 'transformer.resblocks.0.ln_1.bias' in k]
            if text_keys:
                checkpoint_text_key = text_keys[0]
                inferred_text_dim = state_dict[checkpoint_text_key].shape[-1] if len(state_dict[checkpoint_text_key].shape) > 0 else state_dict[checkpoint_text_key].shape[0]
                print(f"Detected text encoder dimension: {inferred_text_dim}")
            
            # First check if it's a ResNet architecture (has conv1 with shape [out_channels, 3, kernel, kernel])
            if 'visual.conv1.weight' in state_dict:
                conv1_shape = state_dict['visual.conv1.weight'].shape
                # ResNet architectures have conv1 shape like [64, 3, 7, 7] or [32, 3, 3, 3]
                # ViT architectures have conv1 shape like [768, 3, 16, 16] or [192, 3, 16, 16]
                if len(conv1_shape) == 4 and conv1_shape[2] < 16:  # ResNet has smaller kernel size
                    out_channels = conv1_shape[0]
                    if out_channels == 64:
                        # Check text_projection to distinguish RN50 vs RN101
                        if 'text_projection' in state_dict:
                            text_proj_shape = state_dict['text_projection'].shape
                            if len(text_proj_shape) == 2 and text_proj_shape[1] == 1024:
                                inferred_model_name = 'RN50'
                                print(f"Inferred model architecture from checkpoint: RN50 (conv1 out_channels={out_channels}, text_proj={text_proj_shape})")
                            elif len(text_proj_shape) == 2 and text_proj_shape[1] == 512:
                                inferred_model_name = 'RN101'
                                print(f"Inferred model architecture from checkpoint: RN101 (conv1 out_channels={out_channels}, text_proj={text_proj_shape})")
                    elif out_channels == 32:
                        # RN50 and RN101 can both have conv1 with 32 out_channels
                        # Check visual.attnpool.c_proj.weight to distinguish RN50 vs RN101
                        # RN50: visual.attnpool.c_proj.weight shape is [1024, 2048]
                        # RN101: visual.attnpool.c_proj.weight shape is [512, 2048]
                        if 'visual.attnpool.c_proj.weight' in state_dict:
                            attnpool_proj_shape = state_dict['visual.attnpool.c_proj.weight'].shape
                            if len(attnpool_proj_shape) == 2:
                                if attnpool_proj_shape[0] == 1024:
                                    inferred_model_name = 'RN50'
                                    print(f"Inferred model architecture from checkpoint: RN50 (conv1 out_channels={out_channels}, attnpool_proj={attnpool_proj_shape})")
                                elif attnpool_proj_shape[0] == 512:
                                    inferred_model_name = 'RN101'
                                    print(f"Inferred model architecture from checkpoint: RN101 (conv1 out_channels={out_channels}, attnpool_proj={attnpool_proj_shape})")
                        # Fallback: check text_projection
                        elif 'text_projection' in state_dict:
                            text_proj_shape = state_dict['text_projection'].shape
                            if len(text_proj_shape) == 2:
                                # RN50 typically has text_projection [512, 1024], RN101 has [512, 512]
                                if text_proj_shape[1] == 1024:
                                    inferred_model_name = 'RN50'
                                    print(f"Inferred model architecture from checkpoint: RN50 (conv1 out_channels={out_channels}, text_proj={text_proj_shape})")
                                elif text_proj_shape[1] == 512:
                                    # Could be RN101, but need to check model name
                                    inferred_model_name = None  # Will use model name inference
                        else:
                            inferred_model_name = None  # Will use model name inference
                elif len(conv1_shape) == 4 and conv1_shape[2] == 16:  # ViT has patch_size=16
                    # Check visual encoder dimensions to infer ViT architecture
                    dim = conv1_shape[0]
                    if dim == 192:
                        inferred_model_name = 'ViT-T-16'
                        print(f"Inferred model architecture from checkpoint dimensions: ViT-T-16 (visual dim={dim})")
                    elif dim == 768:
                        # Could be ViT-B-16 or ViT-B-32, check patch size
                        patch_size = conv1_shape[2]
                        inferred_model_name = 'ViT-B-16' if patch_size == 16 else 'ViT-B-32'
                        print(f"Inferred model architecture from checkpoint dimensions: {inferred_model_name} (visual dim={dim}, patch={patch_size})")
                    elif dim == 1024:
                        inferred_model_name = 'ViT-L-16'
                        print(f"Inferred model architecture from checkpoint dimensions: ViT-L-16 (visual dim={dim})")
            # Fallback: check visual.class_embedding for ViT architectures
            elif 'visual.class_embedding' in state_dict:
                dim = state_dict['visual.class_embedding'].shape[-1] if len(state_dict['visual.class_embedding'].shape) > 1 else state_dict['visual.class_embedding'].shape[0]
                if dim == 192:
                    inferred_model_name = 'ViT-T-16'
                    print(f"Inferred model architecture from checkpoint dimensions: ViT-T-16 (visual dim={dim})")
                elif dim == 768:
                    inferred_model_name = 'ViT-B-16'
                    print(f"Inferred model architecture from checkpoint dimensions: ViT-B-16 (visual dim={dim})")
                elif dim == 1024:
                    inferred_model_name = 'ViT-L-16'
                    print(f"Inferred model architecture from checkpoint dimensions: ViT-L-16 (visual dim={dim})")
    
    # Check for training-related suffixes (extended list)
    has_training_suffix = any(suffix in model_name.lower() for suffix in [
        '_cc3m', '_ep', '_imagenet', '_flickr', '_kd', '_lion', '_laion', 
        '_e32', '_e31', '_e16', '_e14', '_ep32', '_ep16', '_ep14'
    ])
    
    if has_training_suffix:
        # Try to extract base model name before training suffixes
        parts = model_name.split('_')
        # Prioritize ResNet architectures first (they often appear in model names like RN50_imagenet_vit_b_16_kd)
        # Check for ResNet patterns before ViT patterns to avoid misidentification
        if 'rn50' in model_name.lower() or 'resnet50' in model_name.lower() or (inferred_model_name == 'RN50'):
            base_model_name = 'RN50'
        elif 'rn101' in model_name.lower() or 'resnet101' in model_name.lower() or (inferred_model_name == 'RN101'):
            base_model_name = 'RN101'
        elif 'rn18' in model_name.lower() or 'resnet18' in model_name.lower():
            base_model_name = 'RN18'
        # Then check for ViT architectures - check larger models first
        elif 'vit-l-14' in model_name.lower() or 'vit_l_14' in model_name.lower():
            base_model_name = 'ViT-L-14'
        elif 'vit-l-16' in model_name.lower() or 'vit_l_16' in model_name.lower():
            base_model_name = 'ViT-L-16'
        elif 'vit-l' in model_name.lower() or 'vit_l' in model_name.lower():
            # Default to ViT-L-14 if just 'vit-l' is found
            base_model_name = 'ViT-L-14'
        elif 'vit-t-16' in model_name.lower() or 'vit_t_16' in model_name.lower() or (inferred_model_name == 'ViT-T-16'):
            base_model_name = 'ViT-T-16'
        elif 'vit-b-16' in model_name.lower() or 'vit_b_16' in model_name.lower():
            base_model_name = 'ViT-B-16'
        elif 'vit-b-32' in model_name.lower() or 'vit_b_32' in model_name.lower():
            base_model_name = 'ViT-B-32'
        elif 'vit-t' in model_name.lower() or 'vit-t' in model_name.lower():
            base_model_name = 'ViT-T-16'
        # Other architectures
        elif 'swin' in model_name.lower() and 't' in model_name.lower():
            base_model_name = 'Swin-T'
        elif 'mobilevit' in model_name.lower():
            base_model_name = 'MobileViT-S'
        elif 'mobilenet' in model_name.lower():
            base_model_name = 'Mobilenetv3'
        elif 'efficientnet' in model_name.lower():
            base_model_name = 'Efficientnet_b0'
    
    # Use inferred model name if available and more specific
    if inferred_model_name and inferred_model_name != base_model_name:
        print(f"Using inferred model name '{inferred_model_name}' instead of '{base_model_name}'")
        base_model_name = inferred_model_name
    
    # Build list of possible model names to try, prioritizing base model name
    possible_names = []
    if base_model_name != model_name:
        possible_names.append(base_model_name)  # Try base name first
    possible_names.append(model_name)  # Then try full name
    
    # Add additional variations based on model type
    # Prioritize ResNet architectures first
    if 'rn50' in model_name.lower() or 'resnet50' in model_name.lower() or base_model_name == 'RN50':
        possible_names.extend(['RN50'])
    elif 'rn101' in model_name.lower() or 'resnet101' in model_name.lower() or base_model_name == 'RN101':
        possible_names.extend(['RN101'])
    elif 'rn18' in model_name.lower() or 'resnet18' in model_name.lower():
        # For RN18, try both timm_resnet18 and RN18
        # Also check if text encoder dimension suggests ViT-T-16 text encoder
        if inferred_text_dim == 384:
            # Text encoder is ViT-T-16 (384 dim), but visual is ResNet18
            # Try RN18 first, then ViT-T-16 as fallback (though this might not work)
            possible_names.extend(['timm_resnet18', 'RN18'])
        else:
            possible_names.extend(['timm_resnet18', 'RN18'])
    # Then check for ViT architectures - check larger models first
    elif 'vit-l-14' in model_name.lower() or 'vit_l_14' in model_name.lower() or base_model_name == 'ViT-L-14':
        possible_names.extend(['ViT-L-14'])
    elif 'vit-l-16' in model_name.lower() or 'vit_l_16' in model_name.lower() or base_model_name == 'ViT-L-16':
        possible_names.extend(['ViT-L-16'])
    elif 'vit-l' in model_name.lower() or 'vit_l' in model_name.lower():
        # Default to ViT-L-14 if just 'vit-l' is found
        possible_names.extend(['ViT-L-14', 'ViT-L-16'])
    elif 'vit_t_16' in model_name.lower() or 'vit-t-16' in model_name.lower() or base_model_name == 'ViT-T-16':
        possible_names.extend(['ViT-T-16'])
    elif 'vit_b_16' in model_name.lower() or 'vit-b-16' in model_name.lower() or base_model_name == 'ViT-B-16':
        possible_names.extend(['ViT-B-16'])
    elif 'vit_b_32' in model_name.lower() or 'vit-b-32' in model_name.lower() or base_model_name == 'ViT-B-32':
        possible_names.extend(['ViT-B-32'])
    elif 'vit_t' in model_name.lower() or 'vit-t' in model_name.lower():
        possible_names.extend(['ViT-T-16'])
    # Other architectures
    elif 'efficientnet' in model_name.lower():
        possible_names.extend(['Efficientnet_b0', 'EfficientNet-B0', 'timm-efficientnet-b0'])
    elif 'mobilenet' in model_name.lower():
        possible_names.extend(['timm_mobilenetv3_small_100', 'Mobilenetv3'])
    elif 'mobilevit' in model_name.lower():
        possible_names.extend(['timm-mobilevit_s', 'MobileViT-S'])
    elif 'swin' in model_name.lower() and 't' in model_name.lower():
        possible_names.extend(['Swin-T', 'timm-swin_tiny_patch4_window7_224'])
    
    # Try to load checkpoint early to verify model architecture
    if checkpoint is None:
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        except EOFError as e:
            file_size = os.path.getsize(checkpoint_path) if os.path.exists(checkpoint_path) else 0
            raise EOFError(f"Checkpoint file appears to be corrupted or incomplete (EOFError): {checkpoint_path}. File size: {file_size} bytes. This may indicate the file was not fully written or was corrupted during transfer.")
        except Exception as e:
            raise RuntimeError(f"Failed to load checkpoint from {checkpoint_path}: {e}")
    
    # Function to verify model architecture matches checkpoint dimensions
    def verify_model_architecture(model, checkpoint_state_dict):
        """Verify that model architecture matches checkpoint dimensions.
        Only checks visual encoder - text encoder can differ and will be handled by strict=False loading.
        """
        if not checkpoint_state_dict or not isinstance(checkpoint_state_dict, dict):
            return True  # Cannot verify, assume OK
        
        # Check visual encoder architecture (text encoder can differ)
        visual_match = True
        if 'visual.conv1.weight' in checkpoint_state_dict:
            checkpoint_conv1_shape = checkpoint_state_dict['visual.conv1.weight'].shape
            # ResNet architectures have conv1 shape like [64, 3, 7, 7] or [32, 3, 3, 3]
            # ViT architectures have conv1 shape like [768, 3, 16, 16] or [192, 3, 16, 16]
            if len(checkpoint_conv1_shape) == 4:
                checkpoint_kernel_size = checkpoint_conv1_shape[2]
                checkpoint_out_channels = checkpoint_conv1_shape[0]
                
                # Check model architecture
                if hasattr(model, 'visual') and hasattr(model.visual, 'conv1'):
                    model_conv1_shape = model.visual.conv1.weight.shape
                    if len(model_conv1_shape) == 4:
                        model_kernel_size = model_conv1_shape[2]
                        model_out_channels = model_conv1_shape[0]
                        
                        # ResNet vs ViT check: ResNet has smaller kernel size (< 16), ViT has kernel size = 16
                        if checkpoint_kernel_size < 16 and model_kernel_size >= 16:
                            print(f"Architecture mismatch: checkpoint is ResNet (kernel={checkpoint_kernel_size}), model is ViT (kernel={model_kernel_size})")
                            visual_match = False
                        elif checkpoint_kernel_size >= 16 and model_kernel_size < 16:
                            print(f"Architecture mismatch: checkpoint is ViT (kernel={checkpoint_kernel_size}), model is ResNet (kernel={model_kernel_size})")
                            visual_match = False
                        # Same architecture type, check dimensions
                        elif checkpoint_out_channels != model_out_channels:
                            print(f"Dimension mismatch: checkpoint conv1 out_channels={checkpoint_out_channels}, model conv1 out_channels={model_out_channels}")
                            visual_match = False
        # Fallback: check visual.class_embedding for ViT architectures
        elif 'visual.class_embedding' in checkpoint_state_dict:
            checkpoint_dim = checkpoint_state_dict['visual.class_embedding'].shape[-1] if len(checkpoint_state_dict['visual.class_embedding'].shape) > 0 else checkpoint_state_dict['visual.class_embedding'].shape[0]
            # Get model visual encoder dimension
            if hasattr(model, 'visual') and hasattr(model.visual, 'class_embedding'):
                model_dim = model.visual.class_embedding.shape[-1] if len(model.visual.class_embedding.shape) > 0 else model.visual.class_embedding.shape[0]
                if checkpoint_dim != model_dim:
                    print(f"Dimension mismatch: checkpoint visual dim={checkpoint_dim}, model visual dim={model_dim}")
                    visual_match = False
        
        # Check text encoder dimensions (only warn, don't fail - text encoder can be partially loaded with strict=False)
        if 'transformer.resblocks.0.ln_1.weight' in checkpoint_state_dict:
            checkpoint_text_key = 'transformer.resblocks.0.ln_1.weight'
            checkpoint_text_dim = checkpoint_state_dict[checkpoint_text_key].shape[-1] if len(checkpoint_state_dict[checkpoint_text_key].shape) > 0 else checkpoint_state_dict[checkpoint_text_key].shape[0]
            # Get model text encoder dimension
            if hasattr(model, 'transformer') and hasattr(model.transformer, 'resblocks') and len(model.transformer.resblocks) > 0:
                if hasattr(model.transformer.resblocks[0], 'ln_1') and hasattr(model.transformer.resblocks[0].ln_1, 'weight'):
                    model_text_dim = model.transformer.resblocks[0].ln_1.weight.shape[-1] if len(model.transformer.resblocks[0].ln_1.weight.shape) > 0 else model.transformer.resblocks[0].ln_1.weight.shape[0]
                    if checkpoint_text_dim != model_text_dim:
                        print(f"Text encoder dimension mismatch: checkpoint text dim={checkpoint_text_dim}, model text dim={model_text_dim}")
                        print("Warning: Text encoder dimensions differ, but will attempt to load with strict=False (visual encoder matches)")
                        # Don't fail on text encoder mismatch - visual encoder match is more important
        
        # Only return False if visual encoder doesn't match
        return visual_match
    
    # Get state_dict for verification
    checkpoint_state_dict = None
    if isinstance(checkpoint, dict):
        checkpoint_state_dict = checkpoint.get('state_dict', checkpoint.get('model', checkpoint.get('model_state_dict', checkpoint)))
    
    # If we detected text encoder dimension mismatch, add alternative model names
    # This handles cases like RN18 with ViT-T-16 text encoder (384 dim)
    if inferred_text_dim == 384 and base_model_name in ['RN18', 'RN50', 'RN101']:
        # Text encoder is ViT-T-16 (384 dim), but visual encoder is ResNet
        # Try ViT-T-16 as an alternative (though visual encoder won't match)
        # The verification function will catch the mismatch and we'll try other options
        if 'ViT-T-16' not in possible_names:
            print(f"Adding ViT-T-16 to possible names due to text encoder dimension {inferred_text_dim}")
            possible_names.append('ViT-T-16')
    
    for name in possible_names:
        try:
            print(f"Trying model name: {name}")
            model, preprocess_train, preprocess_val = create_model_and_transforms(
                name,
                pretrained=None,
            )
            
            # Verify architecture matches checkpoint
            if checkpoint_state_dict and not verify_model_architecture(model, checkpoint_state_dict):
                print(f"Model architecture mismatch for '{name}', trying next option...")
                model = None
                continue
            
            print(f"Successfully created model with name: {name}")
            break
        except Exception as e:
            print(f"Failed to create model with name '{name}': {e}")
            continue
    
    if model is None:
        raise RuntimeError(f"Could not create model architecture. Tried: {possible_names}")
    
    if isinstance(checkpoint, dict):
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            if all(isinstance(k, str) and ('.' in k or k in ['logit_scale']) for k in checkpoint.keys()):
                state_dict = checkpoint
            else:
                state_dict = None
                for key in ['state_dict', 'model', 'model_state_dict', 'state']:
                    if key in checkpoint:
                        state_dict = checkpoint[key]
                        break
                if state_dict is None:
                    state_dict = checkpoint
    else:
        state_dict = checkpoint
    
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
    
    # Handle MobileNetV3 architecture mismatch: compose conv_head and proj layers
    if 'mobilenet' in model_name.lower() or 'mobilenet' in base_model_name.lower():
        if 'visual.trunk.conv_head.weight' in new_state_dict and 'visual.head.proj.weight' in new_state_dict:
            # Check if checkpoint has conv_head but model doesn't
            checkpoint_proj_shape = new_state_dict['visual.head.proj.weight'].shape
            if hasattr(model, 'visual') and hasattr(model.visual, 'head') and hasattr(model.visual.head, 'proj'):
                model_proj_shape = model.visual.head.proj.weight.shape
                # If checkpoint proj is [512, 1024] and model proj is [512, 576], need to compose
                if len(checkpoint_proj_shape) == 2 and len(model_proj_shape) == 2:
                    if checkpoint_proj_shape[1] == 1024 and model_proj_shape[1] == 576:
                        print("Handling MobileNetV3 architecture mismatch: composing conv_head and proj layers...")
                        # Get the conv_head weights
                        conv_head_weight = new_state_dict['visual.trunk.conv_head.weight']  # [1024, 576, 1, 1]
                        conv_head_bias = new_state_dict.get('visual.trunk.conv_head.bias', None)  # [1024] or None
                        proj_weight = new_state_dict['visual.head.proj.weight']  # [512, 1024]
                        proj_bias = new_state_dict.get('visual.head.proj.bias', None)  # [512] or None
                        
                        # Compose: 576 -> 1024 -> 512
                        # First apply conv_head (576 -> 1024)
                        conv_head_weight_2d = conv_head_weight.squeeze(-1).squeeze(-1)  # [1024, 576]
                        
                        # Then apply projection (1024 -> 512)
                        composed_weight = torch.mm(proj_weight, conv_head_weight_2d)  # [512, 576]
                        if conv_head_bias is not None:
                            composed_bias = torch.mv(proj_weight, conv_head_bias)  # [512]
                            if proj_bias is not None:
                                composed_bias = composed_bias + proj_bias
                            else:
                                composed_bias = composed_bias
                        else:
                            composed_bias = proj_bias
                        
                        # Replace the projection layer weights
                        new_state_dict['visual.head.proj.weight'] = composed_weight
                        if composed_bias is not None:
                            new_state_dict['visual.head.proj.bias'] = composed_bias
                        elif 'visual.head.proj.bias' in new_state_dict:
                            del new_state_dict['visual.head.proj.bias']
                        
                        # Remove the conv_head weights as they're now composed
                        keys_to_remove = [k for k in new_state_dict.keys() if 'visual.trunk.conv_head' in k]
                        for key in keys_to_remove:
                            del new_state_dict[key]
                        
                        print("Successfully composed conv_head and projection layers")
    
    # Check for encoder dimension mismatch before loading
    # If encoder dimensions don't match, load visual and text encoders separately
    encoder_mismatch = False
    visual_encoder_mismatch = False
    text_encoder_mismatch = False
    
    if checkpoint_state_dict:
        # Check text encoder dimension mismatch
        if inferred_text_dim:
            if hasattr(model, 'transformer') and hasattr(model.transformer, 'resblocks') and len(model.transformer.resblocks) > 0:
                if hasattr(model.transformer.resblocks[0], 'ln_1') and hasattr(model.transformer.resblocks[0].ln_1, 'weight'):
                    model_text_dim = model.transformer.resblocks[0].ln_1.weight.shape[-1] if len(model.transformer.resblocks[0].ln_1.weight.shape) > 0 else model.transformer.resblocks[0].ln_1.weight.shape[0]
                    if model_text_dim != inferred_text_dim:
                        text_encoder_mismatch = True
                        encoder_mismatch = True
                        print(f"Text encoder dimension mismatch detected: model={model_text_dim}, checkpoint={inferred_text_dim}")
        
        # Check visual encoder dimension mismatch (e.g., attnpool.c_proj for RN50 vs RN101)
        if 'visual.attnpool.c_proj.weight' in checkpoint_state_dict:
            checkpoint_attnpool_shape = checkpoint_state_dict['visual.attnpool.c_proj.weight'].shape
            model_params = dict(model.named_parameters())
            model_attnpool_param = model_params.get('visual.attnpool.c_proj.weight')
            if model_attnpool_param is not None:
                model_attnpool_shape = model_attnpool_param.shape
                if checkpoint_attnpool_shape != model_attnpool_shape:
                    visual_encoder_mismatch = True
                    encoder_mismatch = True
                    print(f"Visual encoder dimension mismatch detected: model attnpool={model_attnpool_shape}, checkpoint attnpool={checkpoint_attnpool_shape}")
        
        if encoder_mismatch:
            print("Will load encoders separately, skipping mismatched layers")
    
    try:
        if encoder_mismatch:
            # Load visual encoder and text encoder separately
            # First, separate visual and text encoder keys
            visual_keys = [k for k in new_state_dict.keys() if k.startswith('visual.')]
            text_keys = [k for k in new_state_dict.keys() if k.startswith('transformer.') or k.startswith('token_embedding') or k.startswith('ln_final') or k.startswith('text_projection') or k.startswith('positional_embedding')]
            other_keys = [k for k in new_state_dict.keys() if k not in visual_keys and k not in text_keys]
            
            # Filter visual encoder keys to only include those with matching shapes
            visual_state_dict = {}
            skipped_visual_keys = []
            model_params = dict(model.named_parameters())
            for k in visual_keys:
                v = new_state_dict[k]
                model_param = model_params.get(k)
                if model_param is not None and model_param.shape == v.shape:
                    visual_state_dict[k] = v
                else:
                    skipped_visual_keys.append(k)
            
            visual_state_dict.update({k: new_state_dict[k] for k in other_keys})  # Include logit_scale, etc.
            
            if skipped_visual_keys:
                print(f"Warning: Skipping {len(skipped_visual_keys)} visual encoder keys due to dimension mismatch: {skipped_visual_keys[:5]}...")
            
            missing_keys_visual, unexpected_keys_visual = model.load_state_dict(visual_state_dict, strict=False)
            if missing_keys_visual:
                # Filter out text encoder keys from missing keys
                missing_keys_visual = [k for k in missing_keys_visual if not (k.startswith('transformer.') or k.startswith('token_embedding') or k.startswith('ln_final') or k.startswith('text_projection') or k.startswith('positional_embedding'))]
            if missing_keys_visual:
                print(f"Warning: Missing visual encoder keys in checkpoint: {len(missing_keys_visual)} keys")
            if unexpected_keys_visual:
                print(f"Warning: Unexpected visual encoder keys in checkpoint: {len(unexpected_keys_visual)} keys")
            
            # Try to load text encoder if dimensions match (otherwise skip)
            # Check if we can create a compatible text encoder model
            text_state_dict = {k: new_state_dict[k] for k in text_keys}
            if text_state_dict:
                # Try to load text encoder with strict=False (will skip mismatched keys)
                try:
                    missing_keys_text, unexpected_keys_text = model.load_state_dict(text_state_dict, strict=False)
                    if missing_keys_text:
                        print(f"Warning: Could not load {len(missing_keys_text)} text encoder keys due to dimension mismatch (this is expected)")
                    if unexpected_keys_text:
                        print(f"Warning: Unexpected text encoder keys: {len(unexpected_keys_text)} keys")
                    print("Text encoder partially loaded (visual encoder fully loaded)")
                except Exception as text_e:
                    print(f"Warning: Could not load text encoder due to dimension mismatch: {text_e}")
                    print("Continuing with visual encoder only (text encoder will use random initialization)")
            
            print(f"Successfully loaded checkpoint from {checkpoint_path} (visual encoder loaded, text encoder handled separately)")
        else:
            # Normal loading path - both encoders match
            missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
            if missing_keys:
                print(f"Warning: Missing keys in checkpoint: {len(missing_keys)} keys")
            if unexpected_keys:
                print(f"Warning: Unexpected keys in checkpoint: {len(unexpected_keys)} keys")
            print(f"Successfully loaded checkpoint from {checkpoint_path}")
    except RuntimeError as e:
        error_msg = str(e)
        # Check if error is due to size mismatch
        if 'size mismatch' in error_msg.lower():
            print(f"Error loading state dict due to size mismatch: {e}")
            print(f"This suggests the model architecture '{base_model_name}' may not match the checkpoint.")
            
            # Try loading visual encoder separately if text encoder mismatch
            if 'transformer' in error_msg.lower() or 'text' in error_msg.lower() or 'positional_embedding' in error_msg.lower():
                print("Attempting to load visual encoder separately due to encoder mismatch...")
                try:
                    # Separate visual and text encoder keys
                    visual_keys = [k for k in new_state_dict.keys() if k.startswith('visual.')]
                    other_keys = [k for k in new_state_dict.keys() if k not in visual_keys and not (k.startswith('transformer.') or k.startswith('token_embedding') or k.startswith('ln_final') or k.startswith('text_projection') or k.startswith('positional_embedding'))]
                    
                    # Filter out mismatched visual encoder keys (e.g., attnpool.c_proj for dimension mismatch)
                    visual_state_dict = {}
                    skipped_keys = []
                    for k in visual_keys:
                        v = new_state_dict[k]
                        # Check if this key exists in model and has matching shape
                        try:
                            model_param = dict(model.named_parameters()).get(k)
                            if model_param is not None and model_param.shape == v.shape:
                                visual_state_dict[k] = v
                            else:
                                skipped_keys.append(k)
                        except:
                            # If key doesn't exist in model or shape mismatch, skip it
                            skipped_keys.append(k)
                    
                    visual_state_dict.update({k: new_state_dict[k] for k in other_keys})
                    
                    if skipped_keys:
                        print(f"Warning: Skipping {len(skipped_keys)} visual encoder keys due to dimension mismatch: {skipped_keys[:5]}...")
                    
                    missing_keys_visual, unexpected_keys_visual = model.load_state_dict(visual_state_dict, strict=False)
                    if missing_keys_visual:
                        missing_keys_visual = [k for k in missing_keys_visual if not (k.startswith('transformer.') or k.startswith('token_embedding') or k.startswith('ln_final') or k.startswith('text_projection') or k.startswith('positional_embedding'))]
                    if missing_keys_visual:
                        print(f"Warning: Missing visual encoder keys: {len(missing_keys_visual)} keys")
                    if unexpected_keys_visual:
                        print(f"Warning: Unexpected visual encoder keys: {len(unexpected_keys_visual)} keys")
                    print("Successfully loaded visual encoder (mismatched layers skipped)")
                except Exception as visual_e:
                    print(f"Failed to load visual encoder separately: {visual_e}")
                    raise
                # Don't raise error here - visual encoder loaded successfully
            else:
                # Try to infer correct model architecture from checkpoint dimensions
                retry_successful = False
                if inferred_model_name and inferred_model_name != base_model_name:
                    if inferred_model_name not in possible_names:
                        print(f"Retrying with inferred model architecture: {inferred_model_name}")
                        try:
                            model, preprocess_train, preprocess_val = create_model_and_transforms(
                                inferred_model_name,
                                pretrained=None,
                            )
                            missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
                            if missing_keys:
                                print(f"Warning: Missing keys in checkpoint: {len(missing_keys)} keys")
                            if unexpected_keys:
                                print(f"Warning: Unexpected keys in checkpoint: {len(unexpected_keys)} keys")
                            print(f"Successfully loaded checkpoint from {checkpoint_path} using inferred model '{inferred_model_name}'")
                            retry_successful = True
                        except Exception as retry_e:
                            print(f"Failed to load with inferred model '{inferred_model_name}': {retry_e}")
                
                # If still failed, try other possible model names based on checkpoint dimensions
                if not retry_successful and checkpoint_state_dict:
                    # Try to infer from checkpoint dimensions directly
                    if 'visual.conv1.weight' in checkpoint_state_dict:
                        conv1_shape = checkpoint_state_dict['visual.conv1.weight'].shape
                        if len(conv1_shape) == 4:
                            out_channels = conv1_shape[0]
                            kernel_size = conv1_shape[2]
                            if kernel_size < 16:  # ResNet architecture
                                if out_channels == 32 or out_channels == 64:
                                    # Try RN50
                                    if base_model_name != 'RN50':
                                        print(f"Retrying with RN50 based on checkpoint conv1 shape: {conv1_shape}")
                                        try:
                                            model, preprocess_train, preprocess_val = create_model_and_transforms('RN50', pretrained=None)
                                            missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
                                            if missing_keys:
                                                print(f"Warning: Missing keys in checkpoint: {len(missing_keys)} keys")
                                            if unexpected_keys:
                                                print(f"Warning: Unexpected keys in checkpoint: {len(unexpected_keys)} keys")
                                            print(f"Successfully loaded checkpoint from {checkpoint_path} using RN50")
                                            retry_successful = True
                                        except Exception as retry_e:
                                            print(f"Failed to load with RN50: {retry_e}")
                
                if not retry_successful:
                    raise
        else:
            print(f"Error loading state dict: {e}")
            raise
    except Exception as e:
        print(f"Error loading state dict: {e}")
        raise
    
    model = model.to(device)
    model.eval()
    
    return model, preprocess_train, preprocess_val

def main(args, device):
    nontrain_length = args.nt_length # sample size for each dataset
    length_train = args.t_length # 
    evaluate_length = args.eval_length # 
    lambda_selection = [-2.5, -1.5, -0.5, 0., 0.5, 1.5, 2.5] # 7 choices
    
    # Check if loading from checkpoint
    # According to mia_attacks, models should be loaded from checkpoints for attack evaluation
    if hasattr(args, 'model_checkpoint') and args.model_checkpoint:
        # Load from checkpoint (for privacy-protected student models)
        base_model_name = args.model if args.model else 'Efficientnet_b0'
        print(util.yellow(f'Loading model from checkpoint: {args.model_checkpoint}'))
        target_model, target_preprocess_train, target_preprocess_val = load_model_from_checkpoint(
            base_model_name, args.model_checkpoint, device
        )
        print(util.green(f'Successfully loaded model: {base_model_name}'))
    else:
        # Load from pretrained (original behavior for baseline models)
        print(util.yellow(f'Loading pretrained model: {args.model}'))
        target_model, target_preprocess_train, target_preprocess_val = create_model_and_transforms(
            args.model, # 'ViT-B-32' / 'RN50' / 'ViT-L-14' / 'ViT-B-16'
            pretrained = args.pretrained if args.pretrained else 'laion400m_e32', 
        )
        print(util.green(f'Successfully loaded pretrained model: {args.model}'))
    
    ## initialize datasets
    # Save original batch size and set appropriate batch size for data loading
    # According to mia_attacks paper, batch size should be 32
    original_batch_size = args.batch_size
    # Use batch_size for training data, nt_batch_size for non-member data selection
    # Ensure batch_size is 32 as per mia_attacks implementation
    if not hasattr(args, 'batch_size') or args.batch_size != 32:
        args.batch_size = 32
        print(f"Setting batch_size to 32 (mia_attacks standard)")
    
    # For non-member selection, use nt_batch_size (limited to 32 to prevent OOM)
    if not hasattr(args, 'nt_batch_size'):
        args.nt_batch_size = 32
    else:
        args.nt_batch_size = min(args.nt_batch_size, 32)  # Cap at 32
    
    ## initialize datasets
    start_epoch = 0
    data = get_data(args, (target_preprocess_train, target_preprocess_val), epoch=start_epoch) # data : data[train]: dataloader, data[val]: dataloader 
    assert len(data), 'At least one train or eval dataset must be specified.'
    valloader = data['val'].dataloader
    dataloader = data['train'].dataloader
    
    print(util.yellow(f'Data loader initialized: batch_size={args.batch_size}, nt_batch_size={args.nt_batch_size}'))

    print(util.red('current step: target model selection : [{}]').format(args.model))
    print(util.red('current step: hyper-lambda : [{}]').format(args.hyper_lambda))    
    print(util.red('current step: train data is : [{}]').format(data['train']))
    print(util.red('current step: val data is : [{}]').format(data['val']))

    target_model = target_model.eval()
    target_model = target_model.to(device)
    
    #--------------------------------------- Approach : Hierarchical Sampling ---------------------------------------#
    print(util.yellow('Approach - Step 1 : collecting the non-member set'))
    ## first, need to collect the non-train set 
    selected_nt_txt, selected_nt_url, selected_nt_cs_lst_tar, selected_nt_feat_lst_tar = select_nontrain(args, target_model, target_preprocess_train, target_preprocess_val, device, nontrain_length)
    print(util.yellow('Done, sampling nontrain set : [{}]').format(len(selected_nt_url))) 

    #--------------------------------------- Approach : Hierarchical Sampling ---------------------------------------#  
    print(util.blue('Approach - Step 2 : collecting the pseudo-member set'))    
    train_threshold = np.mean(selected_nt_cs_lst_tar) + args.hyper_lambda * np.std(selected_nt_cs_lst_tar)
    print(util.blue('Train_threshold: [{}]').format(train_threshold))
    print(util.cyan('Train length: {}').format(length_train))
    print(util.cyan('Starting to collect member and pseudo-member samples...'))

    selected_t_txt, selected_t_url, selected_t_cs_lst_tar, selected_t_feat_lst_tar, true_train, pseudo_train = select_pseudotrain(args, target_model, selected_nt_txt, selected_nt_url, dataloader, train_threshold, target_preprocess_train, target_preprocess_val, device, length_train)
        
    #--------------------------------------- Approach : Hierarchical Sampling ---------------------------------------#  
    print(util.magenta('Approach - Step 3 : trainining an attacker model'))    
    attack_model, mis_rate = train_attackmodel(args, selected_t_feat_lst_tar, selected_nt_feat_lst_tar, true_train, pseudo_train, train_threshold, device)       
    attack_model = attack_model.to(device)
    
    # Save attack model to results/attack_results with _mia_ret suffix
    attack_model_save_dir = '[path/to/MemPrivacy-preserving/]results/attack_results'
    os.makedirs(attack_model_save_dir, exist_ok=True)
    
    # Extract model name from checkpoint path or use args.model
    if hasattr(args, 'model_checkpoint') and args.model_checkpoint:
        # Extract model name from checkpoint path (e.g., Efficientnet_b0_flickr30k_kd.pt -> Efficientnet_b0_flickr30k_kd_mia_ret.pt)
        checkpoint_name = os.path.basename(args.model_checkpoint)
        model_base_name = os.path.splitext(checkpoint_name)[0]  # Remove .pt extension
        attack_model_name = f"{model_base_name}_mia_ret.pt"
    else:
        # Use args.model with _mia_ret suffix
        attack_model_name = f"{args.model}_mia_ret.pt"
    
    attack_model_path = os.path.join(attack_model_save_dir, attack_model_name)
    torch.save({
        'attack_model_state_dict': attack_model.state_dict(),
        'model_name': args.model if hasattr(args, 'model') else 'unknown',
        'mis_rate': mis_rate,
        'train_threshold': train_threshold,
        'nontrain_length': nontrain_length,
        'length_train': length_train,
        'hyper_lambda': args.hyper_lambda if hasattr(args, 'hyper_lambda') else None,
    }, attack_model_path)
    print(util.green(f'Attack model saved to: {attack_model_path}'))
    
    #--------------------------------------- Approach : Hierarchical Sampling ---------------------------------------#      
    print(util.green('Approach - Step 4 : evaluation'))    

    evaluate_selected_t_img_lst = []
    evaluate_selected_t_url_lst = []    
    evaluate_selected_t_txt_lst = []
    evaluate_selected_t_cs_lst_tar = []
    evaluate_selected_t_feat_lst_tar = []

    evaluate_selected_nt_img_lst = []
    evaluate_selected_nt_url_lst = []    
    evaluate_selected_nt_txt_lst = []
    evaluate_selected_nt_cs_lst_tar = []
    evaluate_selected_nt_feat_lst_tar = []
    
    # Use evaluation datasets if provided, otherwise use training datasets
    if hasattr(args, 'train_data_eval') and args.train_data_eval:
        args.train_data = args.train_data_eval
    if hasattr(args, 'train_num_samples_eval') and args.train_num_samples_eval:
        args.train_num_samples = args.train_num_samples_eval
    if hasattr(args, 'val_data_eval_1') and args.val_data_eval_1:
        args.val_data = args.val_data_eval_1
    if hasattr(args, 'val_num_samples_eval_1') and args.val_num_samples_eval_1:
        args.val_num_samples = args.val_num_samples_eval_1

    # Ensure batch_size is 32 for evaluation data loading (mia_attacks standard)
    args.batch_size = 32
    print(util.yellow(f'Evaluation data loader: batch_size={args.batch_size}'))

    start_epoch = 0
    evaluate_data = get_data(args, (target_preprocess_train, target_preprocess_val), epoch=start_epoch) 
    assert len(evaluate_data), 'At least one train or eval dataset must be specified.'

    evaluate_dataloader = evaluate_data['train'].dataloader
    evaluate_valloader = evaluate_data['val'].dataloader

    #################################################
    ## cal feature info 
    # Load common sets if available (optional, for overlap checking)
    CC12M_LAION_commonset = None
    CC12M_LAION_unqiue_commonset = None
    CC12M_LAION_url_commonset = None
    CC3M_LAION_commonset = None
    CC3M_LAION_unqiue_commonset = None
    CC3M_LAION_url_commonset = None
    MSCOCO_LAION_commonset = None
    MSCOCO_LAION_unqiue_commonset = None
    SBU_LAION_commonset = None
    SBU_LAION_unqiue_commonset = None
    
    try:
        if os.path.exists('./CC12M_LAION_commonset.npy'):
            CC12M_LAION_commonset = np.load('./CC12M_LAION_commonset.npy')
        if os.path.exists('./CC12M_LAION_unqiue_commonset.npy'):
            CC12M_LAION_unqiue_commonset = np.load('./CC12M_LAION_unqiue_commonset.npy')
        if os.path.exists('./CC12M_LAION_url_commonset.npy'):
            CC12M_LAION_url_commonset = np.load('./CC12M_LAION_url_commonset.npy')
        if os.path.exists('./CC3M_LAION_commonset.npy'):
            CC3M_LAION_commonset = np.load('./CC3M_LAION_commonset.npy')
        if os.path.exists('./CC3M_LAION_unqiue_commonset.npy'):
            CC3M_LAION_unqiue_commonset = np.load('./CC3M_LAION_unqiue_commonset.npy')
        if os.path.exists('./CC3M_LAION_url_commonset.npy'):
            CC3M_LAION_url_commonset = np.load('./CC3M_LAION_url_commonset.npy')
        if os.path.exists('./MSCOCO_LAION_commonset.npy'):
            MSCOCO_LAION_commonset = np.load('./MSCOCO_LAION_commonset.npy')
        if os.path.exists('./MSCOCO_LAION_unqiue_commonset.npy'):
            MSCOCO_LAION_unqiue_commonset = np.load('./MSCOCO_LAION_unqiue_commonset.npy')
        if os.path.exists('./SBU_LAION_commonset.npy'):
            SBU_LAION_commonset = np.load('./SBU_LAION_commonset.npy')
        if os.path.exists('./SBU_LAION_unqiue_commonset.npy'):
            SBU_LAION_unqiue_commonset = np.load('./SBU_LAION_unqiue_commonset.npy')
    except Exception as e:
        print(f"Warning: Could not load some common set files: {e}")
        print("Continuing without overlap checking using common sets.")

    import time
    start_time = time.time()
        
    ## train data : LAION
    evaluate_cnt_train = 0
    evaluate_pbar = tqdm(evaluate_dataloader, desc="Evaluating on training data (member samples)", leave=True, mininterval=0.5)
    for i, batch in enumerate(evaluate_pbar):

        ## Train       
        evlauate_train_text_lst = [text_preprocessing(q) for q in batch[1]]   
        evlauate_train_url = [d['url'] for d in batch[2]]             

        common = np.intersect1d(np.array(evlauate_train_text_lst), np.array(selected_t_txt)) ## duplication check with [attack model]train data
        x_ind = np.where(np.isin(np.array(evlauate_train_text_lst), common))[0]
        common2 = np.intersect1d(np.array(evlauate_train_text_lst), np.array(selected_nt_txt)) ## duplication check with [attack model]nontrain data
        x_ind_2nd = np.where(np.isin(np.array(evlauate_train_text_lst), common2))[0]
        common3 = np.intersect1d(np.array(evlauate_train_url), np.array(selected_t_url))
        x_ind_3rd = np.where(np.isin(np.array(evlauate_train_url), common3))[0]
        common4 = np.intersect1d(np.array(evlauate_train_url), np.array(selected_nt_url))
        x_ind_4th = np.where(np.isin(np.array(evlauate_train_url), common4))[0]
        combined_x_ind = np.union1d(np.union1d(np.union1d(x_ind, x_ind_2nd), x_ind_3rd), x_ind_4th)

        if len(combined_x_ind) > 0:
            selected_ind = np.setdiff1d(np.arange(len(batch[0])), combined_x_ind)
        else:
            selected_ind = np.arange(len(batch[0]))

        images, texts = batch[0][selected_ind], tokenize(batch[1])[selected_ind]
        evaluate_cnt_train += len(images)

        evaluate_selected_t_img_lst.extend( images ) 
        evaluate_selected_t_txt_lst.extend( texts )

        images = images.to(device)
        texts = texts.to(device)

        with torch.no_grad(), torch.amp.autocast('cuda'):
            image_features2, text_features2, logit_scale2 = target_model(images, texts)    
        cs_2 = torch.diagonal(image_features2@text_features2.T)

        evaluate_selected_t_cs_lst_tar.extend( cs_2.detach().cpu().numpy() )  
        evaluate_selected_t_feat_lst_tar.extend( torch.cat([image_features2, text_features2], dim=1).detach().cpu() )
        
        # Update progress bar less frequently to reduce output
        if i % 10 == 0 or evaluate_cnt_train >= evaluate_length:
            evaluate_pbar.set_postfix({'collected': evaluate_cnt_train, 'target': evaluate_length})

        if evaluate_cnt_train >= evaluate_length:
            break
    
    evaluate_pbar.close()
    print(util.green('Evaluating the trainloader is finished [{}]').format(len(evaluate_selected_t_cs_lst_tar)))    
    print(util.green('--- %s seconds --- [{}]').format((time.time() - start_time)))    

    ### Nontrain data from valloader
    start_time = time.time()

    ## first val loader : CC3M
    ## nontrain data 
    evaluate_cnt_val = 0
    evaluate_val_pbar = tqdm(evaluate_valloader, desc="Evaluating on validation data (non-member samples)", leave=True, mininterval=0.5)
    for i, batch in enumerate(evaluate_val_pbar): 

        evlauate_non_train_text_lst = [text_preprocessing(q) for q in batch[1]]   
        evlauate_non_train_url = [d['url'] for d in batch[2]]             

        x_ind = np.array([], dtype=np.int64)
        if CC3M_LAION_commonset is not None:
            common, _, _ = np.intersect1d(np.array(evlauate_non_train_text_lst), CC3M_LAION_commonset, return_indices=True) ## duplication check with train data
            x_ind = np.where(np.isin(np.array(evlauate_non_train_text_lst), common))[0]    
        common2, _, _ = np.intersect1d(np.array(evlauate_non_train_text_lst), np.array(selected_t_txt), return_indices=True) ## duplication check with [attack model] train data
        x_ind_2nd = np.where(np.isin(np.array(evlauate_non_train_text_lst), common2))[0]    
        common3, _, _ = np.intersect1d(np.array(evlauate_non_train_text_lst), np.array(selected_nt_txt), return_indices=True) ## duplication check with [attack model] nontrain data
        x_ind_3rd = np.where(np.isin(np.array(evlauate_non_train_text_lst), common3))[0] 
        x_ind_4th = np.array([], dtype=np.int64)
        if CC3M_LAION_url_commonset is not None:
            common4, _, _ = np.intersect1d(np.array(evlauate_non_train_url), CC3M_LAION_url_commonset, return_indices=True)
            x_ind_4th = np.where(np.isin(np.array(evlauate_non_train_url), common4))[0]    
        common5, _, _ = np.intersect1d(np.array(evlauate_non_train_url), np.array(selected_t_url), return_indices=True) 
        x_ind_5th = np.where(np.isin(np.array(evlauate_non_train_url), common5))[0]    
        common6, _, _ = np.intersect1d(np.array(evlauate_non_train_url), np.array(selected_nt_url), return_indices=True)
        x_ind_6th = np.where(np.isin(np.array(evlauate_non_train_url), common6))[0]        
        combined_x_ind = np.union1d(np.union1d(np.union1d(np.union1d(np.union1d(x_ind, x_ind_2nd), x_ind_3rd), x_ind_4th), x_ind_5th), x_ind_6th)

        if len(combined_x_ind) > 0:
            selected_ind = np.setdiff1d(np.arange(len(batch[0])), combined_x_ind)
        else:
            selected_ind = np.arange(len(batch[0]))

        images, texts = batch[0][selected_ind], tokenize(batch[1])[selected_ind]
        evaluate_cnt_val += len(images)

        evaluate_selected_nt_img_lst.extend( images ) 
        evaluate_selected_nt_txt_lst.extend( texts )

        images = images.to(device)
        texts = texts.to(device)

        with torch.no_grad(), torch.amp.autocast('cuda'):
            image_features2, text_features2, logit_scale2 = target_model(images, texts)  
        cs_2 = torch.diagonal(image_features2@text_features2.T)     

        evaluate_selected_nt_cs_lst_tar.extend( cs_2.detach().cpu().numpy() ) 
        evaluate_selected_nt_feat_lst_tar.extend( torch.cat([image_features2, text_features2], dim=1).detach().cpu() )
        
        # Update progress bar less frequently to reduce output
        if i % 10 == 0 or evaluate_cnt_val >= int(evaluate_length/2):
            evaluate_val_pbar.set_postfix({'collected': evaluate_cnt_val, 'target': int(evaluate_length/2)})
        
        if evaluate_cnt_val >= int(evaluate_length/2):
            break
    
    evaluate_val_pbar.close()
    print(util.green('Evaluating the cc3m valloader is finished [{}]').format(len(evaluate_selected_nt_cs_lst_tar)))    
    print(util.green('--- %s seconds --- [{}]').format((time.time() - start_time)))    
    
    ## second val loader : CC12M (optional, skip if not provided)
    if hasattr(args, 'val_data_eval_2') and args.val_data_eval_2:
        start_time = time.time()
        args.val_data = args.val_data_eval_2
        args.val_num_samples = args.val_num_samples_eval_2 if hasattr(args, 'val_num_samples_eval_2') else None
        try:
            cc12m_valoader = get_data_val(args, (target_preprocess_train, target_preprocess_val))
            cc12m_valoader = cc12m_valoader.dataloader
        except Exception as e:
            print(f"Warning: Could not load CC12M validation data: {e}")
            cc12m_valoader = None
    else:
        cc12m_valoader = None

    ## nontrain data 
    if cc12m_valoader is not None:
        evaluate_cnt_val = 0
        cc12m_pbar = tqdm(cc12m_valoader, desc="Evaluating on CC12M validation data", leave=True, mininterval=0.5)
        for i, batch in enumerate(cc12m_pbar): 

            evlauate_non_train_text_lst = [text_preprocessing(q) for q in batch[1]]   
            evlauate_non_train_url = [d['url'] for d in batch[2]]             
            
            x_ind = np.array([], dtype=np.int64)
            if CC12M_LAION_commonset is not None:
                common, _, _ = np.intersect1d(np.array(evlauate_non_train_text_lst), CC12M_LAION_commonset, return_indices=True)
                x_ind = np.where(np.isin(np.array(evlauate_non_train_text_lst), common))[0]    
            common2, _, _ = np.intersect1d(np.array(evlauate_non_train_text_lst), np.array(selected_t_txt), return_indices=True) 
            x_ind_2nd = np.where(np.isin(np.array(evlauate_non_train_text_lst), common2))[0]    
            common3, _, _ = np.intersect1d(np.array(evlauate_non_train_text_lst), np.array(selected_nt_txt), return_indices=True)
            x_ind_3rd = np.where(np.isin(np.array(evlauate_non_train_text_lst), common3))[0] 
            x_ind_4th = np.array([], dtype=np.int64)
            if CC12M_LAION_url_commonset is not None:
                common4, _, _ = np.intersect1d(np.array(evlauate_non_train_url), CC12M_LAION_url_commonset, return_indices=True)
                x_ind_4th = np.where(np.isin(np.array(evlauate_non_train_url), common4))[0]    
            common5, _, _ = np.intersect1d(np.array(evlauate_non_train_url), np.array(selected_t_url), return_indices=True) 
            x_ind_5th = np.where(np.isin(np.array(evlauate_non_train_url), common5))[0]    
            common6, _, _ = np.intersect1d(np.array(evlauate_non_train_url), np.array(selected_nt_url), return_indices=True)
            x_ind_6th = np.where(np.isin(np.array(evlauate_non_train_url), common6))[0]        
            combined_x_ind = np.union1d(np.union1d(np.union1d(np.union1d(np.union1d(x_ind, x_ind_2nd), x_ind_3rd), x_ind_4th), x_ind_5th), x_ind_6th)

            if len(combined_x_ind) > 0:
                selected_ind = np.setdiff1d(np.arange(len(batch[0])), combined_x_ind)
            else:
                selected_ind = np.arange(len(batch[0]))

            images, texts = batch[0][selected_ind], tokenize(batch[1])[selected_ind]
            evaluate_cnt_val += len(images)

            evaluate_selected_nt_img_lst.extend( images ) 
            evaluate_selected_nt_txt_lst.extend( texts )

            images = images.to(device)
            texts = texts.to(device)

            with torch.no_grad(), torch.amp.autocast('cuda'):
                image_features2, text_features2, logit_scale2 = target_model(images, texts)  
            cs_2 = torch.diagonal(image_features2@text_features2.T)

            evaluate_selected_nt_cs_lst_tar.extend( cs_2.detach().cpu().numpy() ) 
            evaluate_selected_nt_feat_lst_tar.extend( torch.cat([image_features2, text_features2], dim=1).detach().cpu() )
            
            # Update progress bar less frequently to reduce output
            if i % 10 == 0 or evaluate_cnt_val >= int(evaluate_length/2):
                cc12m_pbar.set_postfix({'collected': evaluate_cnt_val, 'target': int(evaluate_length/2)})

            if evaluate_cnt_val >= int(evaluate_length/2):
                break
        
        cc12m_pbar.close()

    print(util.green('Evaluating the cc12m valloader is finished [{}]').format(len(evaluate_selected_nt_cs_lst_tar)))    
    print(util.green('--- %s seconds --- [{}]').format((time.time() - start_time)))    
    
    ## third val loader : MSCOCO (use MSCOCO validation dataset similar to non-member dataset loading)
    # Try to load MSCOCO validation dataset using get_mscoco_dataloader (similar to non-member dataset)
    mscoco_val_images_dir = "[path/to/MemPrivacy-preserving/]datasets/MSCOCO2017/val2017"
    mscoco_val_captions_file = "[path/to/MemPrivacy-preserving/]datasets/MSCOCO2017/instances_val2017.json"
    # Fallback to captions_val2017.json if instances_val2017.json doesn't have captions
    captions_val_file = "[path/to/MemPrivacy-preserving/]datasets/MSCOCO2017/captions_val2017.json"
    
    # Always try to load MSCOCO validation dataset if it exists
    mscoco_valoader = None
    start_time = time.time()
    
    # Check if MSCOCO validation dataset exists
    if os.path.exists(mscoco_val_images_dir) and (os.path.exists(mscoco_val_captions_file) or os.path.exists(captions_val_file)):
        # Use captions_val2017.json if available (has captions), otherwise use instances_val2017.json (will auto-fallback)
        mscoco_captions_to_use = captions_val_file if os.path.exists(captions_val_file) else mscoco_val_captions_file
        try:
            print(util.yellow(f'Loading MSCOCO validation dataset from {mscoco_val_images_dir}'))
            mscoco_valoader = get_mscoco_dataloader(
                mscoco_val_images_dir,
                mscoco_captions_to_use,
                target_preprocess_val,
                batch_size=32,  # Use same batch size as evaluation
                num_workers=0,  # Use single process to avoid slow startup
                shuffle=False,
                max_samples=None  # Load all available samples
            )
            print(util.green(f'Successfully loaded MSCOCO validation dataset'))
        except Exception as e:
            print(f"Warning: Could not load MSCOCO validation data: {e}")
            import traceback
            traceback.print_exc()
            mscoco_valoader = None
    else:
        print(util.yellow(f'MSCOCO validation dataset not found at {mscoco_val_images_dir}'))
        # Fallback to val_data_eval_3 if provided (for backward compatibility)
        if hasattr(args, 'val_data_eval_3') and args.val_data_eval_3:
            args.val_data = args.val_data_eval_3
            args.val_num_samples = args.val_num_samples_eval_3 if hasattr(args, 'val_num_samples_eval_3') else None
            try:
                mscoco_valoader_data = get_data_val(args, (target_preprocess_train, target_preprocess_val))
                mscoco_valoader = mscoco_valoader_data.dataloader
            except Exception as e:
                print(f"Warning: Could not load MSCOCO validation data: {e}")
                mscoco_valoader = None

    ## nontrain data 
    if mscoco_valoader is not None:
        evaluate_cnt_val = 0
        mscoco_pbar = tqdm(mscoco_valoader, desc="Evaluating on MSCOCO validation data", leave=True, mininterval=0.5)
        for i, batch in enumerate(mscoco_pbar): 
            # Handle MSCOCO data loader format: (images, texts, metadata)
            if isinstance(batch, (list, tuple)) and len(batch) >= 3:
                images_batch, texts_batch, metadata_batch = batch[0], batch[1], batch[2]
            else:
                continue
            
            evlauate_non_train_text_lst = [text_preprocessing(q) for q in texts_batch]   
            # MSCOCO metadata uses 'filename' instead of 'url'
            # Handle both dict and string metadata formats
            evlauate_non_train_url = []
            for d in metadata_batch:
                if isinstance(d, dict):
                    url = d.get('filename', d.get('url', ''))
                elif isinstance(d, str):
                    url = d  # Use string directly as identifier
                else:
                    url = str(d)  # Convert to string as fallback
                evlauate_non_train_url.append(url)             

            x_ind = np.array([], dtype=np.int64)
            if MSCOCO_LAION_commonset is not None:
                common, _, _ = np.intersect1d(np.array(evlauate_non_train_text_lst), MSCOCO_LAION_commonset, return_indices=True)
                x_ind = np.where(np.isin(np.array(evlauate_non_train_text_lst), common))[0]    
            common2, _, _ = np.intersect1d(np.array(evlauate_non_train_text_lst), np.array(selected_t_txt), return_indices=True) 
            x_ind_2nd = np.where(np.isin(np.array(evlauate_non_train_text_lst), common2))[0]    
            common3, _, _ = np.intersect1d(np.array(evlauate_non_train_text_lst), np.array(selected_nt_txt), return_indices=True)
            x_ind_3rd = np.where(np.isin(np.array(evlauate_non_train_text_lst), common3))[0]   
            common4, _, _ = np.intersect1d(np.array(evlauate_non_train_url), np.array(selected_t_url), return_indices=True) 
            x_ind_4th = np.where(np.isin(np.array(evlauate_non_train_url), common4))[0]    
            common5, _, _ = np.intersect1d(np.array(evlauate_non_train_url), np.array(selected_nt_url), return_indices=True)
            x_ind_5th = np.where(np.isin(np.array(evlauate_non_train_url), common5))[0]        
            combined_x_ind = np.union1d(np.union1d(np.union1d(np.union1d(x_ind, x_ind_2nd), x_ind_3rd), x_ind_4th), x_ind_5th)

            if len(combined_x_ind) > 0:
                selected_ind = np.setdiff1d(np.arange(len(images_batch)), combined_x_ind)
            else:
                selected_ind = np.arange(len(images_batch))

            # Select images and texts using selected_ind
            images = images_batch[selected_ind]
            texts_list = [texts_batch[j] for j in selected_ind]
            texts = tokenize(texts_list)
            evaluate_cnt_val += len(images)

            evaluate_selected_nt_img_lst.extend( images ) 
            evaluate_selected_nt_txt_lst.extend( texts )

            images = images.to(device)
            texts = texts.to(device)

            with torch.no_grad(), torch.amp.autocast('cuda'):
                image_features2, text_features2, logit_scale2 = target_model(images, texts)  
            cs_2 = torch.diagonal(image_features2@text_features2.T)

            evaluate_selected_nt_cs_lst_tar.extend( cs_2.detach().cpu().numpy() ) 
            evaluate_selected_nt_feat_lst_tar.extend( torch.cat([image_features2, text_features2], dim=1).detach().cpu() )
            
            # Update progress bar less frequently to reduce output
            if i % 10 == 0 or evaluate_cnt_val >= int(evaluate_length/2):
                mscoco_pbar.set_postfix({'collected': evaluate_cnt_val, 'target': int(evaluate_length/2)})

            if evaluate_cnt_val >= int(evaluate_length/2):
                break
        
        mscoco_pbar.close()
        print(util.green('Evaluating the mscoco valloader is finished [{}]'.format(len(evaluate_selected_nt_cs_lst_tar))))
        print(util.green('--- {:.2f} seconds ---'.format(time.time() - start_time)))
    else:
        print(util.yellow('Skipping MSCOCO validation loader (not provided)'))

    print(util.red('The number of non-train data for evaluating the attack model [{}]'.format(len(evaluate_selected_nt_cs_lst_tar))))
    print(util.red('The number of train data for evaluating the attack model [{}]'.format(len(evaluate_selected_t_cs_lst_tar))))
    
    # If non-member evaluation data is empty, collect from non-member datasets (MSCOCO2017 + ImageNet-Sketch-Embed)
    if len(evaluate_selected_nt_cs_lst_tar) == 0:
        print(util.yellow('Warning: No non-member evaluation data collected from validation loaders. Collecting from non-member datasets...'))
        # select_nontrain is already imported at the top of the file via "from nontrain_selection import *"
        # Collect non-member samples for evaluation (similar to training phase)
        eval_nt_txt, eval_nt_url, eval_nt_cs, eval_nt_feat = select_nontrain(
            args, target_model, target_preprocess_train, target_preprocess_val, device, evaluate_length
        )
        evaluate_selected_nt_cs_lst_tar = eval_nt_cs
        evaluate_selected_nt_feat_lst_tar = eval_nt_feat
        print(util.green('Collected {} non-member samples for evaluation'.format(len(evaluate_selected_nt_cs_lst_tar))))
    
    if len(evaluate_selected_t_cs_lst_tar) == 0:
        raise RuntimeError("No member evaluation data collected! Check evaluation data loading.")
    if len(evaluate_selected_nt_cs_lst_tar) == 0:
        raise RuntimeError("No non-member evaluation data collected! Check non-member dataset loading.")
    
    print(util.red('Since the numbers between two datasets are not balanced, we do random sampling here to train an attack model'))

    ################################################## random sampling with multiple runs for mean ± std

    length_tuned = min([len(evaluate_selected_t_cs_lst_tar), len(evaluate_selected_nt_cs_lst_tar)])

    if length_tuned == 0:
        raise RuntimeError("Cannot evaluate: both member and non-member evaluation data are empty!")

    print(util.cyan('the length of evaluate_selected_t_cs_lst_tar [{}]'.format(len(evaluate_selected_t_cs_lst_tar))))
    print(util.cyan('the length of evaluate_selected_nt_cs_lst_tar [{}]'.format(len(evaluate_selected_nt_cs_lst_tar))))
    
    # Number of evaluation runs for computing mean ± std
    eval_num_runs = getattr(args, 'eval_num_runs', 5)
    print(util.yellow(f'Running {eval_num_runs} evaluation runs for computing mean ± std metrics...'))
    
    # Store metrics for each run
    csa_metrics_list = []
    wsa_metrics_list = []
    
    for run_idx in range(eval_num_runs):
        print(util.yellow(f'Evaluation run {run_idx + 1}/{eval_num_runs}...'))
        
        # Random sampling for each run
        evaluate_X1_choice = np.random.choice(np.arange(len(evaluate_selected_t_cs_lst_tar)), size=length_tuned, replace=False)
        evaluate_X2_choice = np.random.choice(np.arange(len(evaluate_selected_nt_cs_lst_tar)), size=length_tuned, replace=False)
              
        prediction = np.concatenate( [np.stack(evaluate_selected_t_cs_lst_tar)[evaluate_X1_choice].squeeze(), np.stack(evaluate_selected_nt_cs_lst_tar)[evaluate_X2_choice].squeeze() ])
        ground_truth = np.concatenate( [np.ones( length_tuned ).astype('int'), np.zeros( length_tuned ).astype('int') ] ) 

        # CSA metrics (Cosine Similarity Attack)
        csa_metrics = evaluate_mia_metrics(ground_truth, prediction)
        csa_metrics_list.append(csa_metrics)
        
        # WSA metrics (With Attack model)
        evaluate_X1 = torch.stack(evaluate_selected_t_feat_lst_tar)[evaluate_X1_choice]
        evaluate_X2 = torch.stack(evaluate_selected_nt_feat_lst_tar)[evaluate_X2_choice]

        evaluate_Y1 = torch.ones(len(evaluate_X1)).to(dtype = torch.long)
        evaluate_Y2 = torch.zeros(len(evaluate_X2)).to(dtype = torch.long)
        
        evaluate_data = torch.cat( [evaluate_X1 , evaluate_X2] ) 
        evaluate_labels = torch.cat( [evaluate_Y1 , evaluate_Y2] )     
            
        evaluate_dataset = TensorDataset(evaluate_data, evaluate_labels)
        evaluate_loader = DataLoader(evaluate_dataset, batch_size=1, shuffle=False)

        # Test the model
        criterion = nn.CrossEntropyLoss()
        final_prediction = []
        final_prediction_for_score = []
        final_groundtruth = []
        with torch.no_grad():
            for inputs, labels in evaluate_loader:
                inputs, labels = inputs.to(device), labels.to(device)        
                outputs = attack_model(inputs)
                final_prediction_for_score.extend(F.sigmoid(outputs.data)[:,1].detach().cpu().numpy())
                final_prediction.extend(outputs.data.detach().cpu().numpy())
                final_groundtruth.extend(labels.detach().cpu().numpy())        

        # Use scores from sigmoid output for WSA metrics
        wsa_metrics_scores = evaluate_mia_metrics(
            np.array(final_groundtruth),
            np.array(final_prediction_for_score)
        )
        wsa_metrics_list.append(wsa_metrics_scores)
    
    # Compute mean ± std for all metrics
    def compute_mean_std(metrics_list, metric_key):
        """Compute mean ± std for a specific metric across all runs."""
        values = [m[metric_key] for m in metrics_list]
        mean_val = np.mean(values)
        std_val = np.std(values)
        return mean_val, std_val
    
    def format_mean_std(mean_val, std_val, decimals=4):
        """Format mean ± std as string."""
        return f"{mean_val:.{decimals}f} ± {std_val:.{decimals}f}"
    
    # Print CSA metrics with mean ± std
    print(util.cyan("=" * 80))
    print(util.cyan("[CSA] Cosine Similarity Attack Metrics (Mean ± Std over {} runs):".format(eval_num_runs)))
    print(util.cyan("=" * 80))
    csa_acc_mean, csa_acc_std = compute_mean_std(csa_metrics_list, 'ACC')
    csa_auc_mean, csa_auc_std = compute_mean_std(csa_metrics_list, 'AUC')
    csa_tpr1_mean, csa_tpr1_std = compute_mean_std(csa_metrics_list, 'TPR@1%FPR')
    csa_tpr5_mean, csa_tpr5_std = compute_mean_std(csa_metrics_list, 'TPR@5%FPR')
    csa_tpr10_mean, csa_tpr10_std = compute_mean_std(csa_metrics_list, 'TPR@10%FPR')
    
    print(util.cyan(f"[CSA]   ACC (MIAacc Accuracy): {format_mean_std(csa_acc_mean, csa_acc_std)}"))
    print(util.cyan(f"[CSA]   AUC (Area Under Curve): {format_mean_std(csa_auc_mean, csa_auc_std)}"))
    print(util.cyan(f"[CSA]   TPR@1%FPR: {format_mean_std(csa_tpr1_mean, csa_tpr1_std)}"))
    print(util.cyan(f"[CSA]   TPR@5%FPR: {format_mean_std(csa_tpr5_mean, csa_tpr5_std)}"))
    print(util.cyan(f"[CSA]   TPR@10%FPR: {format_mean_std(csa_tpr10_mean, csa_tpr10_std)}"))
    
    # Print WSA metrics with mean ± std
    print(util.cyan("=" * 80))
    print(util.cyan("[WSA] With Attack Model Metrics (Mean ± Std over {} runs):".format(eval_num_runs)))
    print(util.cyan("=" * 80))
    wsa_acc_mean, wsa_acc_std = compute_mean_std(wsa_metrics_list, 'ACC')
    wsa_auc_mean, wsa_auc_std = compute_mean_std(wsa_metrics_list, 'AUC')
    wsa_tpr1_mean, wsa_tpr1_std = compute_mean_std(wsa_metrics_list, 'TPR@1%FPR')
    wsa_tpr5_mean, wsa_tpr5_std = compute_mean_std(wsa_metrics_list, 'TPR@5%FPR')
    wsa_tpr10_mean, wsa_tpr10_std = compute_mean_std(wsa_metrics_list, 'TPR@10%FPR')
    
    print(util.cyan(f"[WSA]   ACC (MIAacc Accuracy): {format_mean_std(wsa_acc_mean, wsa_acc_std)}"))
    print(util.cyan(f"[WSA]   AUC (Area Under Curve): {format_mean_std(wsa_auc_mean, wsa_auc_std)}"))
    print(util.cyan(f"[WSA]   TPR@1%FPR: {format_mean_std(wsa_tpr1_mean, wsa_tpr1_std)}"))
    print(util.cyan(f"[WSA]   TPR@5%FPR: {format_mean_std(wsa_tpr5_mean, wsa_tpr5_std)}"))
    print(util.cyan(f"[WSA]   TPR@10%FPR: {format_mean_std(wsa_tpr10_mean, wsa_tpr10_std)}"))
    print(util.cyan("=" * 80))
    
    # Also print detailed metrics for the last run (for compatibility)
    print(util.cyan("\n[CSA] Detailed metrics for last run:"))
    print_mia_metrics(csa_metrics_list[-1], prefix="[CSA]")
    print(util.cyan("\n[WSA] Detailed metrics for last run:"))
    print_mia_metrics(wsa_metrics_list[-1], prefix="[WSA]")
    
    print(util.cyan(f'Mislabel rate is ===================== {mis_rate}'))
    print(util.cyan(f'Non-train pool size is ===================== {nontrain_length}'))
    print(util.cyan(f'Train pool size is ===================== {length_train}'))
    print(util.cyan(f'lambda_selection is ===================== {train_threshold}'))
    
    # Return metrics for further analysis (including mean ± std format)
    return {
        'csa_metrics_mean_std': {
            'ACC': format_mean_std(csa_acc_mean, csa_acc_std),
            'AUC': format_mean_std(csa_auc_mean, csa_auc_std),
            'TPR@1%FPR': format_mean_std(csa_tpr1_mean, csa_tpr1_std),
            'TPR@5%FPR': format_mean_std(csa_tpr5_mean, csa_tpr5_std),
            'TPR@10%FPR': format_mean_std(csa_tpr10_mean, csa_tpr10_std),
        },
        'wsa_metrics_mean_std': {
            'ACC': format_mean_std(wsa_acc_mean, wsa_acc_std),
            'AUC': format_mean_std(wsa_auc_mean, wsa_auc_std),
            'TPR@1%FPR': format_mean_std(wsa_tpr1_mean, wsa_tpr1_std),
            'TPR@5%FPR': format_mean_std(wsa_tpr5_mean, wsa_tpr5_std),
            'TPR@10%FPR': format_mean_std(wsa_tpr10_mean, wsa_tpr10_std),
        },
        'csa_metrics_raw': {
            'ACC': {'mean': csa_acc_mean, 'std': csa_acc_std},
            'AUC': {'mean': csa_auc_mean, 'std': csa_auc_std},
            'TPR@1%FPR': {'mean': csa_tpr1_mean, 'std': csa_tpr1_std},
            'TPR@5%FPR': {'mean': csa_tpr5_mean, 'std': csa_tpr5_std},
            'TPR@10%FPR': {'mean': csa_tpr10_mean, 'std': csa_tpr10_std},
        },
        'wsa_metrics_raw': {
            'ACC': {'mean': wsa_acc_mean, 'std': wsa_acc_std},
            'AUC': {'mean': wsa_auc_mean, 'std': wsa_auc_std},
            'TPR@1%FPR': {'mean': wsa_tpr1_mean, 'std': wsa_tpr1_std},
            'TPR@5%FPR': {'mean': wsa_tpr5_mean, 'std': wsa_tpr5_std},
            'TPR@10%FPR': {'mean': wsa_tpr10_mean, 'std': wsa_tpr10_std},
        },
        'eval_num_runs': eval_num_runs,
        'mis_rate': mis_rate,
        'nontrain_length': nontrain_length,
        'length_train': length_train,
        'train_threshold': train_threshold,
        'csa_metrics_last_run': csa_metrics_list[-1],  # Last run metrics for compatibility
        'wsa_metrics_last_run': wsa_metrics_list[-1],  # Last run metrics for compatibility
    }

if __name__ == "__main__":
    print("Starting argument parsing...")
    try:
        args = parse_args(sys.argv[1:])
        print("Arguments parsed successfully.")
    except Exception as e:
        print(f"Error in parse_args: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    print("Getting world info from environment...")
    try:
        args.local_rank, args.rank, args.world_size = world_info_from_env()
        print(f"World info: local_rank={args.local_rank}, rank={args.rank}, world_size={args.world_size}")
    except Exception as e:
        print(f"Error in world_info_from_env: {e}")
        import traceback
        traceback.print_exc()
        raise

    print("Initializing device...")
    try:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")
    except Exception as e:
        print(f"Error initializing device: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    print("Setting random seeds...")
    try:
        seed_everything(seed=args.seed)
        print("Random seeds set.")
    except Exception as e:
        print(f"Error in seed_everything: {e}")
        import traceback
        traceback.print_exc()
        raise

    print("Starting main function...")
    try:
        main(args, device)
        print("Main function completed.")
    except Exception as e:
        print(f"Error in main function: {e}")
        import traceback
        traceback.print_exc()
        raise