import logging
import os
import sys
import random
import json
from datetime import datetime

import numpy as np
import torch
from torch import optim
from torch.cuda.amp import GradScaler
from open_clip import ClipLoss, KDClipLoss, get_cast_dtype

try:
    import wandb
except ImportError:
    wandb = None

try:
    import torch.utils.tensorboard as tensorboard
except ImportError:
    tensorboard = None

try:
    import horovod.torch as hvd
except ImportError:
    hvd = None

from open_clip import create_kd_model_and_transforms, trace_model, get_tokenizer
from training.data import get_data
from training.distributed import is_master, init_distributed_device, world_info_from_env
from training.logger import setup_logging
from training.params import parse_args
from training.scheduler import cosine_lr
from training.train import train_kd_one_epoch, evaluate


def random_seed(seed=42, rank=0):
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    random.seed(seed + rank)


def main(args):
    args = parse_args(args)

    if torch.cuda.is_available():
        # This enables tf32 on Ampere GPUs which is only 8% slower than
        # float16 and almost as accurate as float32
        # This was a default in pytorch until 1.12
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False

    # sanitize model name for filesystem / uri use, easier if we don't use / in name as a rule?
    args.model = args.model.replace('/', '-')
    
    # Sanitize teacher model name and validate it's not a checkpoint path
    if args.t_model.endswith('.pt') or args.t_model.endswith('.pth'):
        # If user accidentally passed checkpoint path, try to extract model name
        # Common patterns: ViT-B-16_xxx.pt -> ViT-B-16, ViT_B_16_xxx.pt -> ViT-B-16
        t_model_name = args.t_model.replace('_', '-').split('_')[0].split('-')[:3]
        if len(t_model_name) >= 2:
            args.t_model = '-'.join(t_model_name[:3])  # e.g., ViT-B-16
            logging.warning(f"Detected checkpoint path in --t-model. Extracted model name: {args.t_model}")
            logging.warning(f"Please use --t-model-checkpoint for checkpoint path, --t-model for model architecture name")
        else:
            raise ValueError(
                f"Invalid --t-model value: {args.t_model}\n"
                f"--t-model should be a model architecture name (e.g., 'ViT-B-16'), not a checkpoint path.\n"
                f"Use --t-model-checkpoint for the checkpoint file path."
            )
    
    args.t_model = args.t_model.replace('/', '-')
    
    # Validate model config files exist
    t_model_config_path = os.path.join(os.getcwd(), 'open_clip/model_configs', args.t_model + '.json')
    s_model_config_path = os.path.join(os.getcwd(), 'open_clip/model_configs', args.model + '.json')
    
    if not os.path.exists(t_model_config_path):
        raise FileNotFoundError(
            f"Teacher model config not found: {t_model_config_path}\n"
            f"Available model configs in open_clip/model_configs/: {', '.join([f.replace('.json', '') for f in os.listdir(os.path.join(os.getcwd(), 'open_clip/model_configs')) if f.endswith('.json')][:10])}...\n"
            f"Please check that --t-model '{args.t_model}' is a valid model architecture name."
        )
    
    if not os.path.exists(s_model_config_path):
        raise FileNotFoundError(
            f"Student model config not found: {s_model_config_path}\n"
            f"Available model configs in open_clip/model_configs/: {', '.join([f.replace('.json', '') for f in os.listdir(os.path.join(os.getcwd(), 'open_clip/model_configs')) if f.endswith('.json')][:10])}...\n"
            f"Please check that --model '{args.model}' is a valid model architecture name."
        )

    with open(t_model_config_path, 'r') as f:
        args.t_embed_dim = json.load(f)['embed_dim']
    with open(s_model_config_path, 'r') as f:
        args.s_embed_dim = json.load(f)['embed_dim']
    
    # get the name of the experiments
    if args.name is None:
        args.name = '-'.join([
            datetime.now().strftime("%Y_%m_%d-%H_%M_%S"),
            f"t_model_{args.t_model}",
            f"s_model_{args.model}",
            f"lr_{args.lr}",
            f"b_{args.batch_size}",
            f"tag_{args.tag}"
        ])

    # discover initial world args early so we can log properly
    args.distributed = False
    args.local_rank, args.rank, args.world_size = world_info_from_env()

    args.log_path = None
    if is_master(args, local=args.log_local):
        log_base_path = os.path.join(args.logs, args.name)
        os.makedirs(log_base_path, exist_ok=True)
        log_filename = f'out-{args.rank}' if args.log_local else 'out.log'
        args.log_path = os.path.join(log_base_path, log_filename)
        if os.path.exists(args.log_path):
            print(
                "Error. Experiment already exists. Use --name {} to specify a new experiment."
            )
            return -1

    # Set logger
    args.log_level = logging.DEBUG if args.debug else logging.INFO
    setup_logging(args.log_path, args.log_level)

    # fully initialize distributed device environment
    device = init_distributed_device(args)

    args.wandb = 'wandb' in args.report_to or 'all' in args.report_to
    args.tensorboard = 'tensorboard' in args.report_to or 'all' in args.report_to
    if is_master(args):
        args.tensorboard_path = os.path.join(args.logs, args.name, "tensorboard") if args.tensorboard else ''
        args.checkpoint_path = os.path.join(args.logs, args.name, "checkpoints")
        for dirname in [args.tensorboard_path, args.checkpoint_path]:
            if dirname:
                os.makedirs(dirname, exist_ok=True)
    else:
        args.tensorboard_path = ''
        args.checkpoint_path = ''

    if args.copy_codebase:
        copy_codebase(args)

    if args.precision == 'fp16':
        logging.warning(
            'It is recommended to use AMP mixed-precision instead of FP16. '
            'FP16 support needs further verification and tuning, especially for train.')

    if args.horovod:
        logging.info(
            f'Running in horovod mode with multiple processes / nodes. Device: {args.device}.'
            f'Process (global: {args.rank}, local {args.local_rank}), total {args.world_size}.')
    elif args.distributed:
        logging.info(
            f'Running in distributed mode with multiple processes. Device: {args.device}.'
            f'Process (global: {args.rank}, local {args.local_rank}), total {args.world_size}.')
    else:
        logging.info(f'Running with a single process. Device {args.device}.')

    random_seed(args.seed, 0)
    model, t_model, preprocess_train, preprocess_val = create_kd_model_and_transforms(
        args.model,
        args.t_model,
        args.pretrained,
        precision=args.precision,
        device=device,
        jit=args.torchscript,
        force_quick_gelu=args.force_quick_gelu,
        force_custom_text=args.force_custom_text,
        pretrained_image=args.pretrained_image,
        image_mean=args.image_mean,
        image_std=args.image_std,
    )
    random_seed(args.seed, args.rank)

    if args.trace:
        model = trace_model(model, batch_size=args.batch_size, device=device)

    if args.lock_image:
        # lock image tower as per LiT - https://arxiv.org/abs/2111.07991
        model.lock_image_tower(
            unlocked_groups=args.lock_image_unlocked_groups,
            freeze_bn_stats=args.lock_image_freeze_bn_stats)
    if args.lock_text:
        model.lock_text_tower(
            unlocked_layers=args.lock_text_unlocked_layers,
            freeze_layer_norm=args.lock_text_freeze_layer_norm)

    if args.grad_checkpointing:
        model.set_grad_checkpointing()

    if is_master(args):
        logging.info("Teacher Visual Params:")
        logging.info(f"{str(sum([i.numel() for i in t_model.visual.parameters()])/1e6)}M")
        logging.info("Teacher Text Params:")
        logging.info(f"{str(sum([i.numel() for i in t_model.transformer.parameters()])/1e6)}M")
        logging.info("Student Visual Params:")
        logging.info(f"{str(sum([i.numel() for i in model.visual.parameters()])/1e6)}M")
        logging.info("Student Text Params:")
        logging.info(f"{str(sum([i.numel() for i in model.transformer.parameters()])/1e6)}M")
        params_file = os.path.join(args.logs, args.name, "params.txt")
        with open(params_file, "w") as f:
            for name in sorted(vars(args)):
                val = getattr(args, name)
                logging.info(f"  {name}: {val}")
                f.write(f"{name}: {val}\n")

    if args.distributed and not args.horovod:
        if args.use_bn_sync:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        ddp_args = {}
        if args.ddp_static_graph:
            # this doesn't exist in older PyTorch, arg only added if enabled
            ddp_args['static_graph'] = True
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device], **ddp_args)

    t_model.eval()
    for t_n, t_p in t_model.named_parameters():
        t_p.requires_grad = False
    
    # Load teacher model checkpoint
    if not os.path.exists(args.t_model_checkpoint):
        raise FileNotFoundError(
            f"Teacher model checkpoint not found: {args.t_model_checkpoint}\n"
            f"Please check the path and ensure the model file exists."
        )
    
    if is_master(args):
        logging.info(f"Loading teacher model from: {args.t_model_checkpoint}")
    
    # PyTorch 2.6+ requires weights_only=False for checkpoints containing numpy objects
    try:
        checkpoint = torch.load(args.t_model_checkpoint, map_location='cpu', weights_only=False)
    except Exception as e:
        raise RuntimeError(
            f"Failed to load teacher model checkpoint from {args.t_model_checkpoint}: {str(e)}\n"
            f"Please ensure the checkpoint file is valid and not corrupted."
        ) from e
    
    # Extract state_dict from checkpoint if it's a full training checkpoint
    # Handle different checkpoint formats
    if isinstance(checkpoint, dict):
        # Try different possible keys for state_dict
        if "state_dict" in checkpoint:
            sd = checkpoint["state_dict"]
        elif "model" in checkpoint:
            sd = checkpoint["model"]
        elif "model_state_dict" in checkpoint:
            sd = checkpoint["model_state_dict"]
        else:
            # If it's a dict but no known key, assume it's the state_dict itself
            # Check if it looks like a state_dict (has parameter tensors)
            if any(isinstance(v, torch.Tensor) for v in checkpoint.values()):
                sd = checkpoint
            else:
                raise ValueError(
                    f"Checkpoint format not recognized. Expected 'state_dict', 'model', or 'model_state_dict' key, "
                    f"or a direct state_dict. Found keys: {list(checkpoint.keys())}"
                )
    else:
        # If checkpoint is not a dict, assume it's the state_dict directly
        sd = checkpoint
    
    # Remove 'module.' prefix if present (from DataParallel/DistributedDataParallel)
    if len(sd) > 0 and next(iter(sd.items()))[0].startswith('module.'):
        sd = {k[len('module.'):]: v for k, v in sd.items()}
    
    # Load state_dict with detailed error reporting
    # Filter out incompatible layers before loading
    t_model_state = t_model.state_dict()
    compatible_sd = {}
    incompatible_keys = []
    
    # Detect checkpoint architecture by examining key patterns
    checkpoint_arch = None
    sd_keys_list = list(sd.keys())
    
    # Check for ResNet architecture patterns
    has_resnet_patterns = any('visual.conv1' in k for k in sd_keys_list) and \
                         any('visual.bn1' in k for k in sd_keys_list) and \
                         any('visual.layer1' in k for k in sd_keys_list)
    
    # Check for ViT architecture patterns
    has_vit_patterns = any('visual.conv_proj' in k for k in sd_keys_list) or \
                      any('visual.class_embedding' in k for k in sd_keys_list) or \
                      any('visual.positional_embedding' in k for k in sd_keys_list) or \
                      any('visual.patches' in k for k in sd_keys_list) or \
                      any('visual.transformer' in k for k in sd_keys_list)
    
    if has_resnet_patterns:
        checkpoint_arch = "ResNet"
    elif has_vit_patterns:
        checkpoint_arch = "ViT"
    
    # Detect expected model architecture
    expected_arch = None
    if hasattr(t_model, 'visual'):
        if hasattr(t_model.visual, 'conv1') and hasattr(t_model.visual, 'bn1'):
            expected_arch = "ResNet"
        elif hasattr(t_model.visual, 'conv_proj') or hasattr(t_model.visual, 'class_embedding'):
            expected_arch = "ViT"
        elif hasattr(t_model.visual, 'patches'):
            expected_arch = "ViT"
    
    # Warn if architecture mismatch detected
    if checkpoint_arch and expected_arch and checkpoint_arch != expected_arch:
        if is_master(args):
            logging.error(f"⚠️  ARCHITECTURE MISMATCH DETECTED ⚠️")
            logging.error(f"Expected model architecture: {expected_arch} ({args.t_model})")
            logging.error(f"Checkpoint architecture: {checkpoint_arch}")
            logging.error(f"Checkpoint file: {args.t_model_checkpoint}")
            logging.error(f"This checkpoint appears to be for a {checkpoint_arch} model, but you're trying to load it into a {expected_arch} model ({args.t_model}).")
            logging.error(f"Please use a checkpoint that matches the {args.t_model} architecture.")
            logging.error(f"Example: Use 'ViT-B-16_lion-400m_e32.pt' for ViT-B-16, not a ResNet checkpoint.")
    
    for key, value in sd.items():
        if key in t_model_state:
            # Check if shapes match
            if t_model_state[key].shape == value.shape:
                compatible_sd[key] = value
            else:
                incompatible_keys.append(f"{key}: checkpoint shape {value.shape} vs model shape {t_model_state[key].shape}")
        else:
            incompatible_keys.append(f"{key}: not found in model")
    
    # Calculate compatibility ratio
    compatibility_ratio = len(compatible_sd) / len(sd) if len(sd) > 0 else 0.0
    
    if is_master(args):
        logging.info(f"Filtering checkpoint: {len(compatible_sd)}/{len(sd)} parameters are compatible ({compatibility_ratio*100:.1f}%)")
        
        # Warn if compatibility is very low (likely architecture mismatch)
        if compatibility_ratio < 0.3:
            logging.error(f"⚠️  VERY LOW COMPATIBILITY ({compatibility_ratio*100:.1f}%) - This suggests an architecture mismatch!")
            logging.error(f"Please verify that the checkpoint matches the {args.t_model} architecture.")
        
        if incompatible_keys:
            logging.warning(f"Incompatible keys (will be skipped): {len(incompatible_keys)} keys")
            if len(incompatible_keys) <= 20:
                for key_info in incompatible_keys:
                    logging.warning(f"  - {key_info}")
            else:
                for key_info in incompatible_keys[:20]:
                    logging.warning(f"  - {key_info}")
                logging.warning(f"  ... and {len(incompatible_keys) - 20} more")
    
    try:
        missing_keys, unexpected_keys = t_model.load_state_dict(compatible_sd, strict=False)
        if is_master(args):
            if missing_keys:
                logging.warning(f"Teacher model missing keys (will use random init): {len(missing_keys)} keys")
                if len(missing_keys) <= 10:
                    logging.warning(f"Missing keys: {missing_keys}")
            if unexpected_keys:
                logging.warning(f"Teacher model unexpected keys (ignored): {len(unexpected_keys)} keys")
                if len(unexpected_keys) <= 10:
                    logging.warning(f"Unexpected keys: {unexpected_keys}")
            logging.info(f"Teacher model loaded successfully from: {args.t_model_checkpoint}")
            logging.info(f"Loaded {len(compatible_sd)} compatible parameters into teacher model")
    except Exception as e:
        raise RuntimeError(
            f"Failed to load state_dict into teacher model: {str(e)}\n"
            f"Please check that the checkpoint matches the teacher model architecture ({args.t_model}).\n"
            f"Consider using a checkpoint specifically trained for {args.t_model}."
        ) from e
    
    loss = KDClipLoss(
        args=args,
        local_loss=args.local_loss,
        gather_with_grad=args.gather_with_grad,
        cache_labels=True,
        rank=args.rank,
        world_size=args.world_size,
        use_horovod=args.horovod).cuda()
    
    # create optimizer and scaler
    optimizer = None
    scaler = None
    
    if args.train_data or args.dataset_type == "synthetic":
        assert not args.trace, 'Cannot train with traced model'

        exclude = lambda n, p: p.ndim < 2 or "bn" in n or "ln" in n or "bias" in n or 'logit_scale' in n
        include = lambda n, p: not exclude(n, p)

        named_parameters = list(model.named_parameters())
        gain_or_bias_params = [p for n, p in named_parameters if exclude(n, p) and p.requires_grad]
        rest_params = [p for n, p in named_parameters if include(n, p) and p.requires_grad]

        optimizer = optim.AdamW(
            [
                {"params": gain_or_bias_params, "weight_decay": 0.},
                {"params": rest_params, "weight_decay": args.wd},
                {"params": loss.parameters()}
            ],
            lr=args.lr,
            betas=(args.beta1, args.beta2),
            eps=args.eps,
        )
        if args.horovod:
            optimizer = hvd.DistributedOptimizer(optimizer, named_parameters=model.named_parameters())
            hvd.broadcast_parameters(model.state_dict(), root_rank=0)
            hvd.broadcast_optimizer_state(optimizer, root_rank=0)

        scaler = GradScaler() if args.precision == "amp" else None

    # optionally resume from a checkpoint
    start_epoch = 0
    if args.resume is not None:
        if os.path.isfile(args.resume):
            # PyTorch 2.6+ requires weights_only=False for checkpoints containing numpy objects
            checkpoint = torch.load(args.resume, map_location='cpu', weights_only=False)
            if 'epoch' in checkpoint:
                # resuming a train checkpoint w/ epoch and optimizer state
                start_epoch = checkpoint["epoch"]
                sd = checkpoint["state_dict"]
                if not args.distributed and next(iter(sd.items()))[0].startswith('module'):
                    sd = {k[len('module.'):]: v for k, v in sd.items()}
                model.load_state_dict(sd)
                if optimizer is not None:
                    optimizer.load_state_dict(checkpoint["optimizer"])
                if scaler is not None and 'scaler' in checkpoint:
                    scaler.load_state_dict(checkpoint['scaler'])
                logging.info(f"=> resuming checkpoint '{args.resume}' (epoch {start_epoch})")
            else:
                # loading a bare (model only) checkpoint for fine-tune or evaluation
                model.load_state_dict(checkpoint)
                logging.info(f"=> loaded checkpoint '{args.resume}' (epoch {start_epoch})")
        else:
            logging.info("=> no checkpoint found at '{}'".format(args.resume))

    # initialize datasets
    data = get_data(args, (preprocess_train, preprocess_val), epoch=start_epoch, tokenizer=get_tokenizer(args.model))
    assert len(data), 'At least one train or eval dataset must be specified.'

    
    # create scheduler if train
    scheduler = None
    if 'train' in data and optimizer is not None:
        total_steps = data["train"].dataloader.num_batches * args.epochs
        # Pass args to scheduler so it can adjust alpha weights
        scheduler = cosine_lr(optimizer, args.lr, args.warmup, total_steps, args=args)

    # determine if this worker should save logs and checkpoints. only do so if it is rank == 0
    args.save_logs = args.logs and args.logs.lower() != 'none' and is_master(args)
    writer = None
    if args.save_logs and args.tensorboard:
        assert tensorboard is not None, "Please install tensorboard."
        writer = tensorboard.SummaryWriter(args.tensorboard_path)

    if args.wandb and is_master(args):
        assert wandb is not None, 'Please install wandb.'
        logging.debug('Starting wandb.')
        args.train_sz = data["train"].dataloader.num_samples
        if args.val_data is not None:
            args.val_sz = data["val"].dataloader.num_samples
        # you will have to configure this for your project!
        wandb.init(
            project="open-clip",
            name=args.name,
            notes=args.wandb_notes,
            tags=[],
            config=vars(args),
        )
        if args.debug:
            wandb.watch(model, log='all')
        wandb.save(params_file)
        logging.debug('Finished loading wandb.')

    if 'train' not in data:
        evaluate(model, data, start_epoch, args, writer)
        return

    if args.t_eval:
        print('evaluate teacher:')
        # Evaluate teacher model: zero-shot classification and other metrics
        from training.train import compute_teacher_metrics
        teacher_metrics = compute_teacher_metrics(t_model, data, start_epoch, args, device)
        teacher_zero_shot = evaluate(t_model, data, start_epoch, args, writer)
        logging.info(f'Teacher Model Zero-shot Eval Epoch {start_epoch}: Top-1: {teacher_zero_shot.get("imagenet-zeroshot-val-top1", 0):.4f}, '
                    f'Top-5: {teacher_zero_shot.get("imagenet-zeroshot-val-top5", 0):.4f}, Top-10: {teacher_zero_shot.get("imagenet-zeroshot-val-top10", 0):.4f}')
    
    for epoch in range(start_epoch, args.epochs):
        if is_master(args):
            logging.info(f'Start epoch {epoch}')

        train_kd_one_epoch(model, t_model, data, epoch, loss, optimizer, scaler, scheduler, args, writer)
        completed_epoch = epoch + 1

        if any(v in data for v in ('val', 'imagenet-val', 'imagenet-v2')):
            # Evaluate student model
            student_metrics = evaluate(model, data, completed_epoch, args, writer)
            
            # Periodically compute teacher metrics for comparison (every 5 epochs or at the end)
            if (completed_epoch % 5 == 0 or completed_epoch == args.epochs) and args.t_eval:
                from training.train import compute_teacher_metrics
                teacher_metrics = compute_teacher_metrics(t_model, data, completed_epoch, args, device)
                if teacher_metrics:
                    logging.info(f'=== Teacher Model Metrics Epoch {completed_epoch} ===')
                    if 'teacher_cosine_sim_matched' in teacher_metrics:
                        logging.info(f'Cosine Similarity - Matched: {teacher_metrics["teacher_cosine_sim_matched"]:.4f}, '
                                    f'Image Align: {teacher_metrics.get("teacher_cosine_sim_image_align", 0):.4f}, '
                                    f'Text Align: {teacher_metrics.get("teacher_cosine_sim_text_align", 0):.4f}')
                    if 'teacher_temp_scaled_matched' in teacher_metrics:
                        logging.info(f'Temperature Scaling - Scaled Matched: {teacher_metrics["teacher_temp_scaled_matched"]:.4f}, '
                                    f'Softmax Matched: {teacher_metrics.get("teacher_temp_softmax_matched", 0):.4f}')
                    if 'teacher_soft_bias' in teacher_metrics:
                        logging.info(f'Soft Bias: {teacher_metrics["teacher_soft_bias"]}')
                    if 'teacher_predictions' in teacher_metrics:
                        logging.info(f'CLIP Soft Bias Prediction Probability: Computed (see detailed results)')
                    logging.info(f'KL Divergence: Computed during training (see training logs for kl_loss)')

        # Saving checkpoints.
        if args.save_logs:
            checkpoint_dict = {
                "epoch": completed_epoch,
                "name": args.name,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
            }
            if scaler is not None:
                checkpoint_dict["scaler"] = scaler.state_dict()

            if completed_epoch == args.epochs or (
                args.save_frequency > 0 and (completed_epoch % args.save_frequency) == 0
            ):
                torch.save(
                    checkpoint_dict,
                    os.path.join(args.checkpoint_path, f"epoch_{completed_epoch}.pt"),
                )
            if args.save_most_recent:
                torch.save(
                    checkpoint_dict,
                    os.path.join(args.checkpoint_path, f"epoch_latest.pt"),
                )
            
            # Save final model to specified output directory
            if completed_epoch == args.epochs:
                output_model_dir = "[path/to/MemPrivacy-preserving/]results/defense_results/privacy-protected_student_models"
                os.makedirs(output_model_dir, exist_ok=True)
                model_name = f"{args.tag}.pt" if hasattr(args, 'tag') and args.tag else f"{args.name}_final.pt"
                final_model_path = os.path.join(output_model_dir, model_name)
                torch.save(checkpoint_dict, final_model_path)
                logging.info(f'Final model saved to {final_model_path}')
                
                # Compute final metrics for both teacher and student models
                logging.info('Computing final metrics for teacher and student models...')
                from training.train import compute_teacher_metrics
                
                # Teacher model final metrics
                if args.t_eval:
                    teacher_final_metrics = compute_teacher_metrics(t_model, data, completed_epoch, args, device)
                    teacher_final_zero_shot = evaluate(t_model, data, completed_epoch, args, writer)
                    logging.info(f'=== Teacher Model Final Metrics ===')
                    logging.info(f'Zero-shot Classification - Top-1: {teacher_final_zero_shot.get("imagenet-zeroshot-val-top1", 0):.4f}, '
                                f'Top-5: {teacher_final_zero_shot.get("imagenet-zeroshot-val-top5", 0):.4f}, '
                                f'Top-10: {teacher_final_zero_shot.get("imagenet-zeroshot-val-top10", 0):.4f}')
                    if teacher_final_metrics:
                        if 'teacher_cosine_sim_matched' in teacher_final_metrics:
                            logging.info(f'Cosine Similarity - Matched: {teacher_final_metrics["teacher_cosine_sim_matched"]:.4f}, '
                                        f'Image Align: {teacher_final_metrics.get("teacher_cosine_sim_image_align", 0):.4f}, '
                                        f'Text Align: {teacher_final_metrics.get("teacher_cosine_sim_text_align", 0):.4f}')
                        if 'teacher_temp_scaled_matched' in teacher_final_metrics:
                            logging.info(f'Temperature Scaling - Scaled Matched: {teacher_final_metrics["teacher_temp_scaled_matched"]:.4f}, '
                                        f'Softmax Matched: {teacher_final_metrics.get("teacher_temp_softmax_matched", 0):.4f}')
                    logging.info(f'KL Divergence: Computed during training (see training logs)')
                    logging.info(f'Note: Soft Bias and CLIP soft bias prediction probability - run evaluation script for details')
                
                # Student model final metrics
                from training.train import compute_student_metrics
                student_final_metrics = evaluate(model, data, completed_epoch, args, writer)
                student_additional_metrics = compute_student_metrics(model, t_model, data, completed_epoch, args, device)
                
                logging.info(f'=== Student Model Final Metrics ===')
                logging.info(f'Zero-shot Classification - Top-1: {student_final_metrics.get("imagenet-zeroshot-val-top1", 0):.4f}, '
                            f'Top-5: {student_final_metrics.get("imagenet-zeroshot-val-top5", 0):.4f}, '
                            f'Top-10: {student_final_metrics.get("imagenet-zeroshot-val-top10", 0):.4f}')
                
                if student_additional_metrics:
                    if 'student_kl_divergence' in student_additional_metrics:
                        logging.info(f'KL Divergence: {student_additional_metrics["student_kl_divergence"]:.4f}')
                    if 'student_cosine_sim_matched' in student_additional_metrics:
                        logging.info(f'Cosine Similarity - Matched: {student_additional_metrics["student_cosine_sim_matched"]:.4f}, '
                                    f'Image Align: {student_additional_metrics.get("student_cosine_sim_image_align", 0):.4f}, '
                                    f'Text Align: {student_additional_metrics.get("student_cosine_sim_text_align", 0):.4f}')
                    if 'student_temp_scaled_matched' in student_additional_metrics:
                        logging.info(f'Temperature Scaling - Scaled Matched: {student_additional_metrics["student_temp_scaled_matched"]:.4f}, '
                                    f'Softmax Matched: {student_additional_metrics.get("student_temp_softmax_matched", 0):.4f}')
                    if 'student_soft_bias' in student_additional_metrics:
                        logging.info(f'Soft Bias: {student_additional_metrics["student_soft_bias"]}')
                    if 'student_predictions' in student_additional_metrics:
                        logging.info(f'CLIP Soft Bias Prediction Probability: Computed (see detailed results)')
                
                logging.info(f'Total Loss, CKD Loss, KL Loss, ICL Loss, Task Loss: See training logs')
                logging.info(f'Note: For detailed Soft Bias, CLIP soft bias prediction probability, and all metrics, '
                            f'please run: python script/eval/evaluate_final_models.py '
                            f'--teacher-model {args.t_model_checkpoint} '
                            f'--student-model {final_model_path} '
                            f'--teacher-model-name {args.t_model} '
                            f'--student-model-name {args.model} '
                            f'--val-data {args.imagenet_val} '
                            f'--output [path/to/MemPrivacy-preserving/]results/evaluation_results.xlsx')

    logging.info(f'The files are saved at {args.logs}')
    if args.wandb and is_master(args):
        wandb.finish()


def copy_codebase(args):
    from shutil import copytree, ignore_patterns
    new_code_path = os.path.join(args.logs, args.name, "code")
    if os.path.exists(new_code_path):
        print(
            f"Error. Experiment already exists at {new_code_path}. Use --name to specify a new experiment."
        )
        return -1
    print(f"Copying codebase to {new_code_path}")
    current_code_path = os.path.realpath(__file__)
    for _ in range(3):
        current_code_path = os.path.dirname(current_code_path)
    copytree(current_code_path, new_code_path, ignore=ignore_patterns('log', 'logs', 'wandb'))
    print("Done copying code.")
    return 1


if __name__ == "__main__":
    main(sys.argv[1:])
