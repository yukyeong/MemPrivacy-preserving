import json
import logging
import os
import pathlib
import re
from copy import deepcopy
from pathlib import Path
from typing import Optional, Tuple, Union

import torch

from .constants import OPENAI_DATASET_MEAN, OPENAI_DATASET_STD
from .model import CLIP, CustomTextCLIP, convert_weights_to_lp, convert_to_custom_text_state_dict,\
    resize_pos_embed, interpolate_pos_embed, get_cast_dtype
from .openai import load_openai_model
from .pretrained import is_pretrained_cfg, get_pretrained_cfg, download_pretrained, list_pretrained_tags_by_model
from .transform import image_transform
from .tokenizer import HFTokenizer, tokenize


_MODEL_CONFIG_PATHS = [Path(__file__).parent / f"model_configs/"]
_MODEL_CONFIGS = {}  # directory (model_name: config) of model architecture configs


def _natural_key(string_):
    return [int(s) if s.isdigit() else s for s in re.split(r'(\d+)', string_.lower())]


def _rescan_model_configs():
    global _MODEL_CONFIGS

    config_ext = ('.json',)
    config_files = []
    for config_path in _MODEL_CONFIG_PATHS:
        if config_path.is_file() and config_path.suffix in config_ext:
            config_files.append(config_path)
        elif config_path.is_dir():
            for ext in config_ext:
                config_files.extend(config_path.glob(f'*{ext}'))

    for cf in config_files:
        with open(cf, 'r') as f:
            model_cfg = json.load(f)
            if all(a in model_cfg for a in ('embed_dim', 'vision_cfg', 'text_cfg')):
                _MODEL_CONFIGS[cf.stem] = model_cfg

    _MODEL_CONFIGS = {k: v for k, v in sorted(_MODEL_CONFIGS.items(), key=lambda x: _natural_key(x[0]))}


_rescan_model_configs()  # initial populate of model config registry


def list_models():
    """ enumerate available model architectures based on config files """
    return list(_MODEL_CONFIGS.keys())


def add_model_config(path):
    """ add model config path or file and update registry """
    if not isinstance(path, Path):
        path = Path(path)
    _MODEL_CONFIG_PATHS.append(path)
    _rescan_model_configs()


def get_model_config(model_name):
    if model_name in _MODEL_CONFIGS:
        return deepcopy(_MODEL_CONFIGS[model_name])
    else:
        return None


def get_tokenizer(model_name):
    config = get_model_config(model_name)
    tokenizer = HFTokenizer(config['text_cfg']['hf_tokenizer_name']) if 'hf_tokenizer_name' in config['text_cfg'] else tokenize
    return tokenizer


def load_state_dict(checkpoint_path: str, map_location='cpu'):
    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    if next(iter(state_dict.items()))[0].startswith('module'):
        state_dict = {k[7:]: v for k, v in state_dict.items()}
    return state_dict


def load_checkpoint(model, checkpoint_path, strict=True):
    state_dict = load_state_dict(checkpoint_path)
    # detect old format and make compatible with new format
    if 'positional_embedding' in state_dict and not hasattr(model, 'positional_embedding'):
        state_dict = convert_to_custom_text_state_dict(state_dict)
    resize_pos_embed(state_dict, model)
    
    # Handle architecture mismatch for Mobilenetv3
    if 'visual.head.proj.weight' in state_dict and hasattr(model.visual, 'head'):
        expected_input_dim = model.visual.head.proj.weight.shape[1]
        checkpoint_input_dim = state_dict['visual.head.proj.weight'].shape[1]
        
        if expected_input_dim != checkpoint_input_dim:
            print(f"Warning: Architecture mismatch detected. Expected {expected_input_dim}, got {checkpoint_input_dim}")
            print("Handling Mobilenetv3 architecture mismatch...")
            
            # For Mobilenetv3, we need to compose the conv_head and projection layers
            if 'visual.trunk.conv_head.weight' in state_dict and 'visual.trunk.conv_head.bias' in state_dict:
                print("Found conv_head weights, composing with projection layer...")
                
                # Get the conv_head weights
                conv_head_weight = state_dict['visual.trunk.conv_head.weight']  # [1024, 576, 1, 1]
                conv_head_bias = state_dict['visual.trunk.conv_head.bias']      # [1024]
                proj_weight = state_dict['visual.head.proj.weight']             # [512, 1024]
                proj_bias = state_dict.get('visual.head.proj.bias', None)       # [512] or None
                
                # Compose: 576 -> 1024 -> 512
                # First apply conv_head (576 -> 1024)
                conv_head_weight_2d = conv_head_weight.squeeze(-1).squeeze(-1)  # [1024, 576]
                
                # Then apply projection (1024 -> 512)
                composed_weight = torch.mm(proj_weight, conv_head_weight_2d)    # [512, 576]
                composed_bias = torch.mv(proj_weight, conv_head_bias)           # [512]
                if proj_bias is not None:
                    composed_bias = composed_bias + proj_bias
                
                # Replace the projection layer weights
                state_dict['visual.head.proj.weight'] = composed_weight
                if proj_bias is not None:
                    state_dict['visual.head.proj.bias'] = composed_bias
                elif 'visual.head.proj.bias' in state_dict:
                    del state_dict['visual.head.proj.bias']
                
                print("Successfully composed conv_head and projection layers")
            
            # Remove the conv_head weights as they're now composed
            keys_to_remove = [k for k in state_dict.keys() if 'visual.trunk.conv_head' in k]
            for key in keys_to_remove:
                del state_dict[key]
            print(f"Removed conv_head keys: {keys_to_remove}")
            
            # Set strict=False to allow missing keys for Mobilenetv3
            if strict:  # Only override if strict was True
                strict = False
    
    # Special handling for Swin-T architecture mismatch
    # Check if this is a Swin-T model by looking at the model name or state dict keys
    is_swin_t = ('Swin-T' in str(type(model)) or 
                 any('swin' in k.lower() for k in state_dict.keys()) or
                 any('layers.0.downsample' in k for k in state_dict.keys()))  # Swin-T has downsample in layer 0
    
    if is_swin_t:
        logging.info("Detected Swin-T architecture mismatch, filtering incompatible keys")
        strict = False
        
        # Filter out incompatible keys for Swin-T
        model_state_dict = model.state_dict()
        filtered_state_dict = {}
        incompatible_keys = []
        
        for key, value in state_dict.items():
            if key in model_state_dict:
                if model_state_dict[key].shape == value.shape:
                    filtered_state_dict[key] = value
                else:
                    incompatible_keys.append(key)
            else:
                incompatible_keys.append(key)
        
        logging.info(f"Filtered {len(incompatible_keys)} incompatible keys, keeping {len(filtered_state_dict)} compatible keys")
        state_dict = filtered_state_dict
    
    incompatible_keys = model.load_state_dict(state_dict, strict=strict)
    return incompatible_keys

def load_mae_checkpoint(model, checkpoint_path, strict=True):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    checkpoint_model = checkpoint['model']
    state_dict = model.state_dict()
    
    for k in ['head.weight', 'head.bias']:
        if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
            print(f"Removing key {k} from pretrained checkpoint")
            del checkpoint_model[k]

    # interpolate position embedding
    interpolate_pos_embed(model, checkpoint_model)
    model.load_state_dict(checkpoint_model, strict=True)
    print('Load MAE-pretrained model successfully!')
    # detect old format and make compatible with new format
    return model

def create_model(
        model_name: str,
        pretrained: Optional[str] = None,
        precision: str = 'fp32',
        device: Union[str, torch.device] = 'cpu',
        jit: bool = False,
        force_quick_gelu: bool = False,
        force_custom_text: bool = False,
        pretrained_image: bool = False,
        cache_dir: Optional[str] = None,
):
    model_name = model_name.replace('/', '-')  # for callers using old naming with / in ViT names
    
    # Handle model name with pretrained tag (e.g., "MobileViT-S_cc3m_12m_ep32", "Efficientnet_b0_cc3m_12m_ep32")
    if '_' in model_name and (pretrained is None or pretrained == ''):
        try:
            # Special handling for timm models (e.g., timm_mobilenetv3_small_100, timm_resnet18)
            if model_name.startswith('timm_'):
                # For timm models, check if the full name exists in model configs
                # If it exists, don't split (it's a valid model name, not a pretrained tag)
                if get_model_config(model_name) is not None:
                    # Full model name exists, don't split
                    pass
                else:
                    # Try to split only if it looks like a pretrained tag pattern
                    # e.g., timm_mobilenetv3_small_100_cc3m_12m_ep32
                    parts = model_name.split('_')
                    if len(parts) > 3:  # More than timm_model_variant
                        # Try to find the model name by checking configs
                        for i in range(2, len(parts)):
                            test_name = '_'.join(parts[:i])
                            if get_model_config(test_name) is not None:
                                model_name = test_name
                                pretrained = '_'.join(parts[i:])
                                break
            # Special handling for models with version numbers (e.g., Efficientnet_b0, Mobilenetv3_small_100)
            elif model_name.startswith('Efficientnet_b'):
                # For Efficientnet_b0_cc3m_12m_ep32 -> Efficientnet_b0, cc3m_12m_ep32
                parts = model_name.split('_')
                if len(parts) >= 3:
                    model_name = '_'.join(parts[:2])  # Efficientnet_b0
                    pretrained = '_'.join(parts[2:])  # cc3m_12m_ep32
            elif model_name.startswith('Mobilenetv3_'):
                # For Mobilenetv3_small_100_cc3m_12m_ep32 -> Mobilenetv3_small_100, cc3m_12m_ep32
                parts = model_name.split('_')
                if len(parts) >= 4:
                    model_name = '_'.join(parts[:3])  # Mobilenetv3_small_100
                    pretrained = '_'.join(parts[3:])  # cc3m_12m_ep32
            else:
                # Default behavior for other models
                # First check if the full name exists as a model config
                if get_model_config(model_name) is not None:
                    # Full model name exists, don't split
                    pass
                else:
                    # Try to split only if it doesn't exist as a full model name
                    model_name, pretrained_tag = model_name.split("_", 1)
                    pretrained = pretrained_tag
        except ValueError:
            pass
    
    if isinstance(device, str):
        device = torch.device(device)

    if pretrained and pretrained.lower() == 'openai':
        logging.info(f'Loading pretrained {model_name} from OpenAI.')
        model = load_openai_model(
            model_name,
            precision=precision,
            device=device,
            jit=jit,
            cache_dir=cache_dir,
        )
    else:
        model_cfg = get_model_config(model_name)
        if model_cfg is not None:
            logging.info(f'Loaded {model_name} model config.')
        else:
            logging.error(f'Model config for {model_name} not found; available models {list_models()}.')
            raise RuntimeError(f'Model config for {model_name} not found.')

        if force_quick_gelu:
            # override for use of QuickGELU on non-OpenAI transformer models
            model_cfg["quick_gelu"] = True

        if pretrained_image:
            if 'timm_model_name' in model_cfg.get('vision_cfg', {}):
                # pretrained weight loading for timm models set via vision_cfg
                model_cfg['vision_cfg']['timm_model_pretrained'] = True
            elif 'mae_model_name' in model_cfg.get('vision_cfg', {}):
                pass
                
            else:
                assert False, 'pretrained image towers currently only supported for timm models'

        cast_dtype = get_cast_dtype(precision)
        custom_text = model_cfg.pop('custom_text', False) or force_custom_text or ('hf_model_name' in model_cfg['text_cfg'])

        if custom_text:
            model = CustomTextCLIP(**model_cfg, cast_dtype=cast_dtype)
        else:
            model = CLIP(**model_cfg, cast_dtype=cast_dtype)
        
        if 'mae_model_name' in model_cfg.get('vision_cfg', {}):
            load_mae_checkpoint(model.visual.backbone, model_cfg['vision_cfg']['mae_model_pretrained'])

        pretrained_cfg = {}
        if pretrained:
            checkpoint_path = ''
            pretrained_cfg = get_pretrained_cfg(model_name, pretrained)
            if pretrained_cfg:
                checkpoint_path = download_pretrained(pretrained_cfg, cache_dir=cache_dir)
            elif os.path.exists(pretrained):
                checkpoint_path = pretrained
            
            # Special handling for MobileViT-S with local model file
            if not checkpoint_path and model_name == 'MobileViT-S' and pretrained == 'cc3m_12m_ep32':
                local_model_path = '[path/to/MemPrivacy-preserving/]pretrained_models/MobileViT-S_cc3m_12m_ep32.pt'
                if os.path.exists(local_model_path):
                    checkpoint_path = local_model_path
            
            # Special handling for Mobilenetv3 with local model file
            if not checkpoint_path and model_name == 'Mobilenetv3' and pretrained == 'cc3m_12m_ep32':
                local_model_path = '[path/to/MemPrivacy-preserving/]pretrained_models/Mobilenetv3_cc3m_12m_ep32.pt'
                if os.path.exists(local_model_path):
                    checkpoint_path = local_model_path
            
            # Special handling for EfficientNet-B0 with local model file
            if not checkpoint_path and model_name == 'EfficientNet-B0' and pretrained == 'cc3m_12m_ep32':
                local_model_path = '[path/to/MemPrivacy-preserving/]pretrained_models/EfficientNet-B0_cc3m_12m_ep32.pt'
                if os.path.exists(local_model_path):
                    checkpoint_path = local_model_path
            
            # Special handling for Efficientnet_b0 with local model file
            if not checkpoint_path and model_name == 'Efficientnet_b0' and pretrained == 'cc3m_12m_ep32':
                local_model_path = '[path/to/MemPrivacy-preserving/]pretrained_models/EfficientNet-B0_cc3m_12m_ep32.pt'
                if os.path.exists(local_model_path):
                    checkpoint_path = local_model_path
            
            # Special handling for Swin-T with local model file
            if not checkpoint_path and model_name == 'Swin-T' and pretrained == 'cc3m_12m_ep32':
                local_model_path = '[path/to/MemPrivacy-preserving/]pretrained_models/Swin-T_cc3m_12m_ep32.pt'
                if os.path.exists(local_model_path):
                    checkpoint_path = local_model_path
            
            # Special handling for ViT-B-16 with local model file
            if not checkpoint_path and model_name == 'ViT-B-16' and pretrained == 'cc3m_12m_ep32':
                local_model_path = '[path/to/MemPrivacy-preserving/]pretrained_models/ViT_B_16_cc3m_12m_ep32.pt'
                if os.path.exists(local_model_path):
                    checkpoint_path = local_model_path

            if checkpoint_path:
                logging.info(f'Loading pretrained {model_name} weights ({pretrained}).')
                # Use strict=False for Swin-T due to architecture mismatch
                if model_name == 'Swin-T':
                    load_checkpoint(model, checkpoint_path, strict=False)
                else:
                    load_checkpoint(model, checkpoint_path)
            else:
                error_str = (
                    f'Pretrained weights ({pretrained}) not found for model {model_name}.'
                    f'Available pretrained tags ({list_pretrained_tags_by_model(model_name)}.')
                logging.warning(error_str)
                raise RuntimeError(error_str)

        model.to(device=device)
        if precision in ("fp16", "bf16"):
            convert_weights_to_lp(model, dtype=torch.bfloat16 if precision == 'bf16' else torch.float16)

        # set image / mean metadata from pretrained_cfg if available, or use default
        model.visual.image_mean = pretrained_cfg.get('mean', None) or OPENAI_DATASET_MEAN
        model.visual.image_std = pretrained_cfg.get('std', None) or OPENAI_DATASET_STD

        if jit:
            model = torch.jit.script(model)

    return model


def create_model_and_transforms(
        model_name: str,
        pretrained: Optional[str] = None,
        precision: str = 'fp32',
        device: Union[str, torch.device] = 'cpu',
        jit: bool = False,
        force_quick_gelu: bool = False,
        force_custom_text: bool = False,
        pretrained_image: bool = False,
        image_mean: Optional[Tuple[float, ...]] = None,
        image_std: Optional[Tuple[float, ...]] = None,
        cache_dir: Optional[str] = None,
):
    model = create_model(
        model_name,
        pretrained,
        precision=precision,
        device=device,
        jit=jit,
        force_quick_gelu=force_quick_gelu,
        force_custom_text=force_custom_text,
        pretrained_image=pretrained_image,
        cache_dir=cache_dir,
    )

    image_mean = image_mean or getattr(model.visual, 'image_mean', None)
    image_std = image_std or getattr(model.visual, 'image_std', None)
    preprocess_train = image_transform(
        model.visual.image_size,
        is_train=True,
        mean=image_mean,
        std=image_std
    )
    preprocess_val = image_transform(
        model.visual.image_size,
        is_train=False,
        mean=image_mean,
        std=image_std
    )

    return model, preprocess_train, preprocess_val



def create_kd_model_and_transforms(
        model_name: str,
        teacher_model_name: str,
        pretrained: Optional[str] = None,
        precision: str = 'fp32',
        device: Union[str, torch.device] = 'cpu',
        jit: bool = False,
        force_quick_gelu: bool = False,
        force_custom_text: bool = False,
        pretrained_image: bool = False,
        image_mean: Optional[Tuple[float, ...]] = None,
        image_std: Optional[Tuple[float, ...]] = None,
        cache_dir: Optional[str] = None,
):
    model = create_model(
        model_name,
        pretrained,
        precision=precision,
        device=device,
        jit=jit,
        force_quick_gelu=force_quick_gelu,
        force_custom_text=force_custom_text,
        pretrained_image=pretrained_image,
        cache_dir=cache_dir,
    )

    t_model = create_model(
        teacher_model_name,
        pretrained,
        precision=precision,
        device=device,
        jit=jit,
        force_quick_gelu=force_quick_gelu,
        force_custom_text=force_custom_text,
        pretrained_image=pretrained_image,
        cache_dir=cache_dir,
    )

    image_mean = image_mean or getattr(model.visual, 'image_mean', None)
    image_std = image_std or getattr(model.visual, 'image_std', None)
    preprocess_train = image_transform(
        model.visual.image_size,
        is_train=True,
        mean=image_mean,
        std=image_std
    )
    preprocess_val = image_transform(
        model.visual.image_size,
        is_train=False,
        mean=image_mean,
        std=image_std
    )

    return model, t_model, preprocess_train, preprocess_val



def create_model_from_pretrained(
        model_name: str,
        pretrained: str,
        precision: str = 'fp32',
        device: Union[str, torch.device] = 'cpu',
        jit: bool = False,
        force_quick_gelu: bool = False,
        force_custom_text: bool = False,
        return_transform: bool = True,
        image_mean: Optional[Tuple[float, ...]] = None,
        image_std: Optional[Tuple[float, ...]] = None,
        cache_dir: Optional[str] = None,
):
    if not is_pretrained_cfg(model_name, pretrained) and not os.path.exists(pretrained):
        raise RuntimeError(
            f'{pretrained} is not a valid pretrained cfg or checkpoint for {model_name}.'
            f' Use open_clip.list_pretrained() to find one.')

    model = create_model(
        model_name,
        pretrained,
        precision=precision,
        device=device,
        jit=jit,
        force_quick_gelu=force_quick_gelu,
        force_custom_text=force_custom_text,
        cache_dir=cache_dir,
    )

    if not return_transform:
        return model

    image_mean = image_mean or getattr(model.visual, 'image_mean', None)
    image_std = image_std or getattr(model.visual, 'image_std', None)
    preprocess = image_transform(
        model.visual.image_size,
        is_train=False,
        mean=image_mean,
        std=image_std
    )

    return model, preprocess
