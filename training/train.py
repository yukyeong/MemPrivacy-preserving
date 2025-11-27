import json
import logging
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

try:
    import wandb
except ImportError:
    wandb = None

from open_clip import ClipLoss, KDClipLoss, get_cast_dtype
from .distributed import is_master
from .zero_shot import zero_shot_eval
from .precision import get_autocast

# Import cosine similarity calculator and temperature scaling
import sys
import os
# Add script/eval directory to path for cosine_sim and temperature_scaling import
# __file__ is src/training/train.py, so we need to go up 3 levels to get project root
_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_eval_path = os.path.join(_project_root, 'script', 'eval')
if os.path.exists(_eval_path):
    _eval_path = os.path.abspath(_eval_path)
    if _eval_path not in sys.path:
        sys.path.insert(0, _eval_path)
try:
    from cosine_sim import CosineSimilarityCalculator
except ImportError as e:
    logging.warning(f"Failed to import CosineSimilarityCalculator: {e}. Cosine similarity metrics will not be computed.")
    CosineSimilarityCalculator = None

try:
    from temperature_scaling import TemperatureScaling
except ImportError as e:
    logging.warning(f"Failed to import TemperatureScaling: {e}. Temperature scaling metrics will not be computed.")
    TemperatureScaling = None

try:
    from clip_soft_bias import CLIPSoftBiasCalculator
except ImportError as e:
    logging.warning(f"Failed to import CLIPSoftBiasCalculator: {e}. Soft bias metrics will not be computed.")
    CLIPSoftBiasCalculator = None


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def unwrap_model(model):
    if hasattr(model, 'module'):
        return model.module
    else:
        return model


def train_one_epoch(model, data, epoch, optimizer, scaler, scheduler, args, tb_writer=None):
    device = torch.device(args.device)
    autocast = get_autocast(args.precision)
    cast_dtype = get_cast_dtype(args.precision)

    model.train()
    loss = ClipLoss(
        local_loss=args.local_loss,
        gather_with_grad=args.gather_with_grad,
        cache_labels=True,
        rank=args.rank,
        world_size=args.world_size,
        use_horovod=args.horovod)

    data['train'].set_epoch(epoch)  # set epoch in process safe manner via sampler or shared_epoch
    dataloader = data['train'].dataloader
    num_batches_per_epoch = dataloader.num_batches
    sample_digits = math.ceil(math.log(dataloader.num_samples + 1, 10))

    loss_m = AverageMeter()
    batch_time_m = AverageMeter()
    data_time_m = AverageMeter()
    end = time.time()
    for i, batch in enumerate(dataloader):
        step = num_batches_per_epoch * epoch + i
        
        if not args.skip_scheduler:
            scheduler(step)

        images, texts = batch
        images = images.to(device=device, dtype=cast_dtype, non_blocking=True)
        texts = texts.to(device=device, non_blocking=True)

        data_time_m.update(time.time() - end)
        optimizer.zero_grad()

        with autocast():
            image_features, text_features, logit_scale = model(images, texts)
            total_loss = loss(image_features, text_features, logit_scale)

        if scaler is not None:
            scaler.scale(total_loss).backward()
            if args.horovod:
                optimizer.synchronize()
                scaler.unscale_(optimizer)
                if args.grad_clip_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm, norm_type=2.0)
                with optimizer.skip_synchronize():
                    scaler.step(optimizer)
            else:
                if args.grad_clip_norm is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm, norm_type=2.0)
                scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            if args.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm, norm_type=2.0)
            optimizer.step()

        # Note: we clamp to 4.6052 = ln(100), as in the original paper.
        with torch.no_grad():
            unwrap_model(model).logit_scale.clamp_(0, math.log(100))

        batch_time_m.update(time.time() - end)
        end = time.time()
        batch_count = i + 1
        if is_master(args) and (i % 100 == 0 or batch_count == num_batches_per_epoch):
            batch_size = len(images)
            num_samples = batch_count * batch_size * args.world_size
            samples_per_epoch = dataloader.num_samples
            percent_complete = 100.0 * batch_count / num_batches_per_epoch

            # NOTE loss is coarsely sampled, just master node and per log update
            loss_m.update(total_loss.item(), batch_size)
            logit_scale_scalar = logit_scale.item()
            logging.info(
                f"Train Epoch: {epoch} [{num_samples:>{sample_digits}}/{samples_per_epoch} ({percent_complete:.0f}%)] "
                f"Loss: {loss_m.val:#.5g} ({loss_m.avg:#.4g}) "
                f"Data (t): {data_time_m.avg:.3f} "
                f"Batch (t): {batch_time_m.avg:.3f}, {args.batch_size*args.world_size / batch_time_m.val:#g}/s "
                f"LR: {optimizer.param_groups[0]['lr']:5f} "
                f"Logit Scale: {logit_scale_scalar:.3f}"
            )

            # Save train loss / etc. Using non avg meter values as loggers have their own smoothing
            log_data = {
                "loss": loss_m.val,
                "data_time": data_time_m.val,
                "batch_time": batch_time_m.val,
                "samples_per_scond": args.batch_size*args.world_size / batch_time_m.val,
                "scale":  logit_scale_scalar,
                "lr": optimizer.param_groups[0]["lr"]
            }
            for name, val in log_data.items():
                name = "train/" + name
                if tb_writer is not None:
                    tb_writer.add_scalar(name, val, step)
                if args.wandb:
                    assert wandb is not None, 'Please install wandb.'
                    wandb.log({name: val, 'step': step})

            # resetting batch / data time meters per log window
            batch_time_m.reset()
            data_time_m.reset()
    # end for

    
def train_kd_one_epoch(model, t_model, data, epoch, loss, optimizer, scaler, scheduler, args, tb_writer=None):
    device = torch.device(args.device)
    autocast = get_autocast(args.precision)
    cast_dtype = get_cast_dtype(args.precision)

    model.train()
    
    data['train'].set_epoch(epoch)  # set epoch in process safe manner via sampler or shared_epoch
    dataloader = data['train'].dataloader
    num_batches_per_epoch = dataloader.num_batches
    sample_digits = math.ceil(math.log(dataloader.num_samples + 1, 10))

    loss_m = AverageMeter()
    loss_task = AverageMeter()
    loss_icl = AverageMeter()
    loss_ckd = AverageMeter()
    loss_kl = AverageMeter()  # Raw KL divergence loss (unweighted)
    loss_fd = AverageMeter()  # Feature Distillation loss (weighted)
    batch_time_m = AverageMeter()
    data_time_m = AverageMeter()
    
    # Initialize cosine similarity calculator if available
    cosine_calculator = None
    if CosineSimilarityCalculator is not None:
        cosine_calculator = CosineSimilarityCalculator(device=device)
    
    # Initialize temperature scaling calculator if available
    # Default temperature is 4.0, can be configured via args if needed
    temperature_scaler = None
    default_temperature = getattr(args, 'temperature', 4.0)
    if TemperatureScaling is not None:
        temperature_scaler = TemperatureScaling(temperature=default_temperature, device=device)
        logging.info(f"Temperature scaling initialized with T={default_temperature}")
    
    # Average meters for cosine similarity metrics
    cos_sim_matched_m = AverageMeter()
    cos_sim_non_matched_m = AverageMeter()
    cos_sim_image_align_m = AverageMeter()
    cos_sim_text_align_m = AverageMeter()
    
    # Average meters for temperature scaling metrics
    temp_scaled_matched_m = AverageMeter()
    temp_scaled_non_matched_m = AverageMeter()
    temp_softmax_matched_m = AverageMeter()
    temp_softmax_non_matched_m = AverageMeter()
    
    end = time.time()
    for i, batch in enumerate(dataloader):
        step = num_batches_per_epoch * epoch + i
        
        if not args.skip_scheduler:
            scheduler(step)

        images, texts = batch
        images = images.to(device=device, dtype=cast_dtype, non_blocking=True)
        texts = texts.to(device=device, non_blocking=True)

        data_time_m.update(time.time() - end)
        optimizer.zero_grad()

        with autocast():
            image_features, text_features, logit_scale = model(images, texts, distill=True, mask_ratio=args.mask_ratio)

            with torch.no_grad():
                t_image_features, t_text_features, t_logit_scale = t_model(images, texts)

            losses = loss(image_features, text_features, logit_scale, \
                t_image_features, t_text_features, t_logit_scale)
             
            task_loss, ckd_loss, icl_loss, cross_kd_loss, fd_loss, gd_loss, afd_loss, kl_loss = losses
            # Get alpha weights (may be adjusted by scheduler)
            alpha_ckd = getattr(args, 'alpha_ckd_loss', 1.0)
            alpha_icl = getattr(args, 'alpha_icl_loss', 1.0)
            alpha_clastask = getattr(args, 'alpha_clastask_loss', 1.0)
            alpha_fd = getattr(args, 'alpha_fd_loss', 0.0)
            
            # Debug: Log raw task_loss before weighting (for first few batches)
            if i < 5 and is_master(args):
                raw_task_loss = task_loss.item() / alpha_clastask if alpha_clastask > 0 else task_loss.item()
                logging.debug(f"Batch {i}: Raw task_loss={raw_task_loss:.6f}, alpha_clastask={alpha_clastask:.4f}, weighted_task_loss={task_loss.item():.6f}")
            
            # Compute weighted total loss (Cross KD Loss):
            # Total Loss = ckd_loss + kl_loss + fd_loss * alpha_fd_loss + alpha_clastask_loss * task_loss
            # Note: ckd_loss and task_loss are already weighted in loss.py, but we use the formula as specified
            # fd_loss is already weighted in loss.py (fd_loss = alpha_fd_loss * raw_fd_loss)
            # If alpha_fd_loss is 0, fd_loss will be 0 and won't contribute to total_loss
            # So the formula becomes: total_loss = ckd_loss + kl_loss + fd_loss + task_loss
            total_loss = ckd_loss + kl_loss + task_loss
            if alpha_fd > 0.:
                total_loss = total_loss + fd_loss
            
            # Check for NaN or Inf values in losses and fix them
            if torch.isnan(total_loss) or torch.isinf(total_loss):
                logging.warning(f"NaN/Inf detected in total_loss at batch {i}. "
                              f"ckd_loss={ckd_loss.item():.6f}, kl_loss={kl_loss.item():.6f}, "
                              f"fd_loss={fd_loss.item():.6f}, task_loss={task_loss.item():.6f}")
                
                # Instead of skipping, replace NaN losses with zero and continue
                # This allows training to continue while avoiding NaN propagation
                if torch.isnan(ckd_loss) or torch.isinf(ckd_loss):
                    ckd_loss = torch.tensor(0.0, device=ckd_loss.device, requires_grad=True)
                if torch.isnan(kl_loss) or torch.isinf(kl_loss):
                    kl_loss = torch.tensor(0.0, device=kl_loss.device, requires_grad=True)
                if torch.isnan(fd_loss) or torch.isinf(fd_loss):
                    fd_loss = torch.tensor(0.0, device=fd_loss.device, requires_grad=True)
                if torch.isnan(task_loss) or torch.isinf(task_loss):
                    task_loss = torch.tensor(0.0, device=task_loss.device, requires_grad=True)
                
                # Recompute total_loss with fixed components
                total_loss = ckd_loss + kl_loss + task_loss
                if alpha_fd > 0.:
                    total_loss = total_loss + fd_loss
                
                if torch.isnan(total_loss) or torch.isinf(total_loss):
                    # If still NaN, use a very small value to allow backward pass
                    total_loss = torch.tensor(1e-8, device=total_loss.device, requires_grad=True)
                    logging.warning(f"Total loss still NaN after fixing components, using small value: {total_loss.item()}")
            
            # Check for NaN in logit_scale
            if torch.isnan(logit_scale) or torch.isinf(logit_scale):
                logging.warning(f"NaN/Inf detected in logit_scale at batch {i}. Resetting to default value.")
                with torch.no_grad():
                    unwrap_model(model).logit_scale.data.fill_(np.log(1 / 0.07))
                logit_scale = unwrap_model(model).logit_scale.exp()
            
            # Compute cosine similarity metrics if calculator is available
            if cosine_calculator is not None:
                with torch.no_grad():
                    # Compute teacher-student similarity statistics
                    sim_stats = cosine_calculator.compute_teacher_student_similarity(
                        student_image_features=image_features,
                        student_text_features=text_features,
                        teacher_image_features=t_image_features,
                        teacher_text_features=t_text_features,
                        normalize=True
                    )
                    
                    # Update average meters
                    batch_size = len(images)
                    cos_sim_matched_m.update(sim_stats['student_mean_matched_sim'], batch_size)
                    cos_sim_non_matched_m.update(sim_stats['student_mean_non_matched_sim'], batch_size)
                    cos_sim_image_align_m.update(sim_stats['image_feature_alignment'], batch_size)
                    cos_sim_text_align_m.update(sim_stats['text_feature_alignment'], batch_size)
            
            # Compute temperature scaling metrics if calculator is available
            if temperature_scaler is not None:
                with torch.no_grad():
                    # Compute temperature-scaled similarity statistics
                    temp_stats = temperature_scaler.compute_teacher_student_temperature_stats(
                        student_image_features=image_features,
                        student_text_features=text_features,
                        teacher_image_features=t_image_features,
                        teacher_text_features=t_text_features,
                        temperature=default_temperature,
                        normalize=True
                    )
                    
                    # Update average meters
                    batch_size = len(images)
                    temp_scaled_matched_m.update(temp_stats['student_scaled_mean_matched'], batch_size)
                    temp_scaled_non_matched_m.update(temp_stats['student_scaled_mean_non_matched'], batch_size)
                    temp_softmax_matched_m.update(temp_stats['student_softmax_mean_matched'], batch_size)
                    temp_softmax_non_matched_m.update(temp_stats['student_softmax_mean_non_matched'], batch_size)

        # Set default gradient clipping if not specified (helps prevent NaN)
        if not hasattr(args, 'grad_clip_norm') or args.grad_clip_norm is None:
            args.grad_clip_norm = 1.0  # Default gradient clipping norm
        
        if scaler is not None:
            scaler.scale(total_loss).backward()
            if args.horovod:
                optimizer.synchronize()
                scaler.unscale_(optimizer)
                # Always clip gradients to prevent NaN
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm, norm_type=2.0)
                if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                    # Instead of skipping, fix NaN gradients by zeroing them
                    logging.warning(f"NaN/Inf in gradient norm at batch {i}. Zeroing NaN gradients.")
                    for param in model.parameters():
                        if param.grad is not None:
                            if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                                param.grad.zero_()
                    # Recompute grad_norm after fixing
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm, norm_type=2.0)
                    if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                        grad_norm = torch.tensor(0.0, device=grad_norm.device)
                with optimizer.skip_synchronize():
                    scaler.step(optimizer)
            else:
                scaler.unscale_(optimizer)
                # Always clip gradients to prevent NaN
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm, norm_type=2.0)
                if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                    # Instead of skipping, fix NaN gradients by zeroing them
                    logging.warning(f"NaN/Inf in gradient norm at batch {i}. Zeroing NaN gradients.")
                    for param in model.parameters():
                        if param.grad is not None:
                            if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                                param.grad.zero_()
                    # Recompute grad_norm after fixing
                    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm, norm_type=2.0)
                    if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                        grad_norm = torch.tensor(0.0, device=grad_norm.device)
                scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            # Always clip gradients to prevent NaN
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm, norm_type=2.0)
            if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                # Instead of skipping, fix NaN gradients by zeroing them
                logging.warning(f"NaN/Inf in gradient norm at batch {i}. Zeroing NaN gradients.")
                for param in model.parameters():
                    if param.grad is not None:
                        if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                            param.grad.zero_()
                # Recompute grad_norm after fixing
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip_norm, norm_type=2.0)
                if torch.isnan(grad_norm) or torch.isinf(grad_norm):
                    grad_norm = torch.tensor(0.0, device=grad_norm.device)
            optimizer.step()

        # Note: we clamp to 4.6052 = ln(100), as in the original paper.
        # Also check for NaN/Inf and reset if needed
        with torch.no_grad():
            logit_scale_param = unwrap_model(model).logit_scale
            if torch.isnan(logit_scale_param) or torch.isinf(logit_scale_param):
                logging.warning(f"NaN/Inf in logit_scale parameter at batch {i}. Resetting to default.")
                logit_scale_param.data.fill_(np.log(1 / 0.07))
            logit_scale_param.clamp_(0, math.log(100))

        batch_time_m.update(time.time() - end)
        end = time.time()
        batch_count = i + 1
        if is_master(args) and (i % 100 == 0 or batch_count == num_batches_per_epoch):
            batch_size = len(images)
            num_samples = batch_count * batch_size * args.world_size
            samples_per_epoch = dataloader.num_samples
            percent_complete = 100.0 * batch_count / num_batches_per_epoch

            # NOTE loss is coarsely sampled, just master node and per log update
            loss_m.update(total_loss.item(), batch_size)
            loss_task.update(task_loss.item(), batch_size)
            loss_icl.update(icl_loss.item(), batch_size)
            loss_ckd.update(ckd_loss.item(), batch_size)
            loss_kl.update(kl_loss.item(), batch_size)  # Raw KL divergence
            logit_scale_scalar = logit_scale.item()
            
            # Get current alpha weights (they may be adjusted by scheduler)
            alpha_ckd = getattr(args, 'alpha_ckd_loss', 1.0)
            alpha_icl = getattr(args, 'alpha_icl_loss', 1.0)
            alpha_clastask = getattr(args, 'alpha_clastask_loss', 1.0)
            alpha_fd = getattr(args, 'alpha_fd_loss', 0.0)
            
            # Update and log FD loss only if alpha_fd_loss > 0
            if alpha_fd > 0.:
                loss_fd.update(fd_loss.item(), batch_size)  # Feature Distillation loss (weighted)
            
            # Build log message
            log_msg = (
                f"Train Epoch: {epoch} [{num_samples:>{sample_digits}}/{samples_per_epoch} ({percent_complete:.0f}%)] "
                f"Total Loss (Cross KD): {loss_m.val:#.5g} ({loss_m.avg:#.4g}) "
                f"Task Loss (clastask_loss): {loss_task.val:#.5g} ({loss_task.avg:#.4g}) "
                f"CKD Loss: {loss_ckd.val:#.5g} ({loss_ckd.avg:#.4g}) "
                f"KL Loss: {loss_kl.val:#.5g} ({loss_kl.avg:#.4g}) "
            )
            if alpha_fd > 0.:
                log_msg += f"FD Loss: {loss_fd.val:#.5g} ({loss_fd.avg:#.4g}) "
            log_msg += (
                f"ICL Loss: {loss_icl.val:#.5g} ({loss_icl.avg:#.4g}) "
                f"Alpha CKD: {alpha_ckd:.4f} Alpha ICL: {alpha_icl:.4f} Alpha Clastask: {alpha_clastask:.4f}"
            )
            if alpha_fd > 0.:
                log_msg += f" Alpha FD: {alpha_fd:.4f}"
            log_msg += (
                f" Data (t): {data_time_m.avg:.3f} "
                f"Batch (t): {batch_time_m.avg:.3f}, {args.batch_size*args.world_size / batch_time_m.val:#g}/s "
                f"LR: {optimizer.param_groups[0]['lr']:5f} "
                f"Logit Scale: {logit_scale_scalar:.3f}"
            )
            
            # Add cosine similarity metrics if available
            if cosine_calculator is not None:
                log_msg += (
                    f" | CosSim Matched: {cos_sim_matched_m.val:.4f} ({cos_sim_matched_m.avg:.4f}) "
                    f"CosSim NonMatched: {cos_sim_non_matched_m.val:.4f} ({cos_sim_non_matched_m.avg:.4f}) "
                    f"ImgAlign: {cos_sim_image_align_m.val:.4f} ({cos_sim_image_align_m.avg:.4f}) "
                    f"TextAlign: {cos_sim_text_align_m.val:.4f} ({cos_sim_text_align_m.avg:.4f})"
                )
            
            # Add temperature scaling metrics if available
            if temperature_scaler is not None:
                log_msg += (
                    f" | TempScaled Matched: {temp_scaled_matched_m.val:.4f} ({temp_scaled_matched_m.avg:.4f}) "
                    f"TempScaled NonMatched: {temp_scaled_non_matched_m.val:.4f} ({temp_scaled_non_matched_m.avg:.4f}) "
                    f"TempSoftmax Matched: {temp_softmax_matched_m.val:.4f} ({temp_softmax_matched_m.avg:.4f}) "
                    f"TempSoftmax NonMatched: {temp_softmax_non_matched_m.val:.4f} ({temp_softmax_non_matched_m.avg:.4f}) "
                    f"T={default_temperature:.2f}"
                )
            
            # Note: Soft Bias and CLIP soft bias prediction probability are computed
            # periodically (every 10 epochs) or at the end of training to avoid slowing down training
            # They will be logged separately when computed
            
            logging.info(log_msg)

            # Save train loss / etc. Using non avg meter values as loggers have their own smoothing
            log_data = {
                "loss": loss_m.val,
                "data_time": data_time_m.val,
                "batch_time": batch_time_m.val,
                "samples_per_scond": args.batch_size*args.world_size / batch_time_m.val,
                "scale":  logit_scale_scalar,
                "lr": optimizer.param_groups[0]["lr"]
            }
            
            # Add cosine similarity metrics to log data if available
            if cosine_calculator is not None:
                log_data.update({
                    "cos_sim_matched": cos_sim_matched_m.val,
                    "cos_sim_non_matched": cos_sim_non_matched_m.val,
                    "cos_sim_image_alignment": cos_sim_image_align_m.val,
                    "cos_sim_text_alignment": cos_sim_text_align_m.val,
                })
            
            # Add temperature scaling metrics to log data if available
            if temperature_scaler is not None:
                log_data.update({
                    "temp_scaled_matched": temp_scaled_matched_m.val,
                    "temp_scaled_non_matched": temp_scaled_non_matched_m.val,
                    "temp_softmax_matched": temp_softmax_matched_m.val,
                    "temp_softmax_non_matched": temp_softmax_non_matched_m.val,
                    "temperature": default_temperature,
                })
            
            for name, val in log_data.items():
                name = "train/" + name
                if tb_writer is not None:
                    tb_writer.add_scalar(name, val, step)
                if args.wandb:
                    assert wandb is not None, 'Please install wandb.'
                    wandb.log({name: val, 'step': step})

            # resetting batch / data time meters per log window
            batch_time_m.reset()
            data_time_m.reset()
    
    
def compute_teacher_metrics(t_model, data, epoch, args, device):
    """
    Compute teacher model metrics: KL divergence, Cosine Similarity, 
    Soft Bias, CLIP soft bias prediction probability, Temperature Scaling.
    
    Args:
        t_model: Teacher model
        data: Data dictionary
        epoch: Current epoch
        args: Training arguments
        device: Device to use
        
    Returns:
        Dictionary of computed metrics
    """
    metrics = {}
    if not is_master(args):
        return metrics
    
    t_model.eval()
    
    # Initialize calculators
    cosine_calculator = None
    if CosineSimilarityCalculator is not None:
        cosine_calculator = CosineSimilarityCalculator(device=device)
    
    temperature_scaler = None
    default_temperature = getattr(args, 'temperature', 4.0)
    if TemperatureScaling is not None:
        temperature_scaler = TemperatureScaling(temperature=default_temperature, device=device)
    
    soft_bias_calculator = None
    if CLIPSoftBiasCalculator is not None:
        soft_bias_calculator = CLIPSoftBiasCalculator(device=device)
    
    # Compute metrics on a sample batch from validation set
    # Use training set if available, as it has consistent tokenization
    if 'train' in data:
        dataloader = data['train'].dataloader
    elif 'val' in data or 'imagenet-val' in data:
        val_key = 'imagenet-val' if 'imagenet-val' in data else 'val'
        dataloader = data[val_key].dataloader
    else:
        return metrics
    
    # Get teacher model's context_length
    t_context_length = None
    if hasattr(t_model, 'context_length'):
        t_context_length = t_model.context_length
    elif hasattr(t_model, 'transformer') and hasattr(t_model.transformer, 'context_length'):
        t_context_length = t_model.transformer.context_length
    
    # Get a sample batch
    sample_batch = None
    sample_indices = None
    for batch_idx, batch in enumerate(dataloader):
        sample_batch = batch
        sample_indices = list(range(batch_idx * dataloader.batch_size, 
                                   min((batch_idx + 1) * dataloader.batch_size, len(dataloader.dataset))))
        break
    
    if sample_batch is not None:
        images, texts = sample_batch
        images = images.to(device)
        
        # Check if text sequence length matches teacher model's expectations
        if t_context_length is not None and texts.size(1) != t_context_length:
            # Text sequence length mismatch - try to get raw captions and re-tokenize
            try:
                from open_clip import get_tokenizer
                t_model_name = getattr(args, 't_model', None)
                if t_model_name:
                    t_tokenizer = get_tokenizer(t_model_name)
                    # Try to get raw captions from dataset
                    dataset = dataloader.dataset
                    raw_captions = []
                    for idx in sample_indices[:len(images)]:
                        if hasattr(dataset, 'captions'):
                            # JsonDataset or CsvDataset
                            raw_captions.append(dataset.captions[idx])
                        elif hasattr(dataset, '__getitem__'):
                            # Try to get caption from dataset
                            try:
                                _, caption_text = dataset[idx]
                                if isinstance(caption_text, str):
                                    raw_captions.append(caption_text)
                                else:
                                    # If it's already tokenized, we can't recover the original text
                                    logging.warning(f"Cannot recover raw caption from tokenized text at index {idx}")
                                    raw_captions = None
                                    break
                            except Exception:
                                raw_captions = None
                                break
                        else:
                            raw_captions = None
                            break
                    
                    if raw_captions and len(raw_captions) == len(images):
                        # Re-tokenize with teacher's tokenizer
                        texts = t_tokenizer(raw_captions).to(device)
                        logging.info(f"Re-tokenized texts with teacher tokenizer: {texts.size(1)} tokens")
                    else:
                        logging.warning(f"Text sequence length mismatch: {texts.size(1)} vs {t_context_length}. "
                                      f"Could not recover raw captions. Skipping teacher metrics computation.")
                        return metrics
            except Exception as e:
                logging.warning(f"Could not handle text sequence length mismatch: {e}. Skipping teacher metrics.")
                return metrics
        else:
            texts = texts.to(device)
        
        with torch.no_grad():
            # Get teacher features
            t_image_features, t_text_features, t_logit_scale = t_model(images, texts)
            
            # Compute KL divergence (using dummy student features for comparison)
            # In practice, KL divergence is computed during training
            # Here we compute it as a reference
            t_logits_per_image = t_logit_scale * F.normalize(t_image_features, dim=-1) @ F.normalize(t_text_features, dim=-1).T
            t_logits_per_text = t_logits_per_image.T
            
            # Compute Cosine Similarity
            if cosine_calculator is not None:
                # For teacher model, we compare with itself (identity)
                sim_stats = cosine_calculator.compute_teacher_student_similarity(
                    student_image_features=t_image_features,
                    student_text_features=t_text_features,
                    teacher_image_features=t_image_features,
                    teacher_text_features=t_text_features,
                    normalize=True
                )
                metrics['teacher_cosine_sim_matched'] = sim_stats.get('student_mean_matched_sim', 0.0)
                metrics['teacher_cosine_sim_image_align'] = sim_stats.get('image_feature_alignment', 0.0)
                metrics['teacher_cosine_sim_text_align'] = sim_stats.get('text_feature_alignment', 0.0)
                
                # Compute Temperature Scaling
                if temperature_scaler is not None:
                    temp_stats = temperature_scaler.compute_teacher_student_temperature_stats(
                        student_image_features=t_image_features,
                        student_text_features=t_text_features,
                        teacher_image_features=t_image_features,
                        teacher_text_features=t_text_features,
                        temperature=default_temperature,
                        normalize=True
                    )
                    metrics['teacher_temp_scaled_matched'] = temp_stats.get('student_scaled_mean_matched', 0.0)
                    metrics['teacher_temp_softmax_matched'] = temp_stats.get('student_softmax_mean_matched', 0.0)
    
    # Compute Soft Bias (requires dataset path and model loading)
    # Note: Soft Bias calculation is computationally expensive and requires loading images
    # We'll compute it periodically (every 10 epochs) or at the end of training
    if soft_bias_calculator is not None and hasattr(args, 'imagenet_val') and args.imagenet_val:
        try:
            val_dataset_path = args.imagenet_val
            if os.path.exists(val_dataset_path) and (epoch % 10 == 0 or epoch == args.epochs):
                # Only compute soft bias periodically to avoid slowing down training
                max_samples = getattr(args, 'soft_bias_max_samples', 500)  # Use smaller subset during training
                class_names = getattr(args, 'soft_bias_classes', None) or soft_bias_calculator.default_classes
                
                # Get preprocess function from model
                # For KD models, we need to get the preprocess from the model creation
                from open_clip import create_model_and_transforms
                _, _, preprocess = create_model_and_transforms(
                    getattr(args, 't_model', 'Efficientnet_b0'), pretrained=None
                )
                
                # Load dataset images
                image_files = soft_bias_calculator.load_dataset_images(val_dataset_path, max_samples)
                
                if image_files:
                    # Calculate soft bias
                    soft_bias = soft_bias_calculator.calculate_soft_bias(
                        t_model, preprocess, image_files, class_names, 
                        batch_size=getattr(args, 'batch_size', 32)
                    )
                    metrics['teacher_soft_bias'] = soft_bias
                    
                    # Calculate prediction probabilities (sample)
                    predictions = soft_bias_calculator.calculate_prediction_probabilities(
                        t_model, preprocess, image_files[:100], class_names,  # Use smaller subset for predictions
                        batch_size=getattr(args, 'batch_size', 32)
                    )
                    metrics['teacher_predictions'] = predictions
                    logging.info(f"Teacher Soft Bias computed at epoch {epoch}: {soft_bias}")
        except Exception as e:
            logging.warning(f"Failed to compute teacher soft bias at epoch {epoch}: {e}")
    
    return metrics


def compute_student_metrics(model, t_model, data, epoch, args, device):
    """
    Compute student model metrics: KL divergence, Cosine Similarity, 
    Soft Bias, CLIP soft bias prediction probability, Temperature Scaling.
    
    Args:
        model: Student model
        t_model: Teacher model (for comparison)
        data: Data dictionary
        epoch: Current epoch
        args: Training arguments
        device: Device to use
        
    Returns:
        Dictionary of computed metrics
    """
    metrics = {}
    if not is_master(args):
        return metrics
    
    model.eval()
    t_model.eval()
    
    # Initialize calculators
    cosine_calculator = None
    if CosineSimilarityCalculator is not None:
        cosine_calculator = CosineSimilarityCalculator(device=device)
    
    temperature_scaler = None
    default_temperature = getattr(args, 'temperature', 4.0)
    if TemperatureScaling is not None:
        temperature_scaler = TemperatureScaling(temperature=default_temperature, device=device)
    
    soft_bias_calculator = None
    if CLIPSoftBiasCalculator is not None:
        soft_bias_calculator = CLIPSoftBiasCalculator(device=device)
    
    # Compute metrics on a sample batch from validation set
    if 'train' in data:
        dataloader = data['train'].dataloader
    elif 'val' in data or 'imagenet-val' in data:
        val_key = 'imagenet-val' if 'imagenet-val' in data else 'val'
        dataloader = data[val_key].dataloader
    else:
        return metrics
    
    # Get a sample batch
    sample_batch = None
    for batch_idx, batch in enumerate(dataloader):
        sample_batch = batch
        break
    
    if sample_batch is not None:
        images, texts = sample_batch
        images = images.to(device)
        texts = texts.to(device)
        
        with torch.no_grad():
            # Get student and teacher features
            image_features, text_features, logit_scale = model(images, texts)
            t_image_features, t_text_features, t_logit_scale = t_model(images, texts)
            
            # Compute KL divergence
            from open_clip.loss import DistillKL
            kl_loss_fn = DistillKL(T=1)
            s_logits_per_image = logit_scale * F.normalize(image_features, dim=-1) @ F.normalize(text_features, dim=-1).T
            t_logits_per_image = t_logit_scale * F.normalize(t_image_features, dim=-1) @ F.normalize(t_text_features, dim=-1).T
            s_logits_per_text = s_logits_per_image.T
            t_logits_per_text = t_logits_per_image.T
            
            kl_loss_raw = (kl_loss_fn(s_logits_per_image, t_logits_per_image) + 
                          kl_loss_fn(s_logits_per_text, t_logits_per_text)) / 2
            metrics['student_kl_divergence'] = kl_loss_raw.item()
            
            # Compute Cosine Similarity
            if cosine_calculator is not None:
                sim_stats = cosine_calculator.compute_teacher_student_similarity(
                    student_image_features=image_features,
                    student_text_features=text_features,
                    teacher_image_features=t_image_features,
                    teacher_text_features=t_text_features,
                    normalize=True
                )
                metrics['student_cosine_sim_matched'] = sim_stats.get('student_mean_matched_sim', 0.0)
                metrics['student_cosine_sim_image_align'] = sim_stats.get('image_feature_alignment', 0.0)
                metrics['student_cosine_sim_text_align'] = sim_stats.get('text_feature_alignment', 0.0)
                
                # Compute Temperature Scaling
                if temperature_scaler is not None:
                    temp_stats = temperature_scaler.compute_teacher_student_temperature_stats(
                        student_image_features=image_features,
                        student_text_features=text_features,
                        teacher_image_features=t_image_features,
                        teacher_text_features=t_text_features,
                        temperature=default_temperature,
                        normalize=True
                    )
                    metrics['student_temp_scaled_matched'] = temp_stats.get('student_scaled_mean_matched', 0.0)
                    metrics['student_temp_softmax_matched'] = temp_stats.get('student_softmax_mean_matched', 0.0)
    
    # Compute Soft Bias (requires dataset path and model loading)
    if soft_bias_calculator is not None and hasattr(args, 'imagenet_val') and args.imagenet_val:
        try:
            val_dataset_path = args.imagenet_val
            if os.path.exists(val_dataset_path) and (epoch % 10 == 0 or epoch == args.epochs):
                max_samples = getattr(args, 'soft_bias_max_samples', 500)
                class_names = getattr(args, 'soft_bias_classes', None) or soft_bias_calculator.default_classes
                
                from open_clip import create_model_and_transforms
                _, _, preprocess = create_model_and_transforms(
                    getattr(args, 'model', 'timm-efficientnet-b0'), pretrained=None
                )
                
                image_files = soft_bias_calculator.load_dataset_images(val_dataset_path, max_samples)
                
                if image_files:
                    soft_bias = soft_bias_calculator.calculate_soft_bias(
                        model, preprocess, image_files, class_names, 
                        batch_size=getattr(args, 'batch_size', 32)
                    )
                    metrics['student_soft_bias'] = soft_bias
                    
                    predictions = soft_bias_calculator.calculate_prediction_probabilities(
                        model, preprocess, image_files[:100], class_names,
                        batch_size=getattr(args, 'batch_size', 32)
                    )
                    metrics['student_predictions'] = predictions
                    logging.info(f"Student Soft Bias computed at epoch {epoch}: {soft_bias}")
        except Exception as e:
            logging.warning(f"Failed to compute student soft bias at epoch {epoch}: {e}")
    
    return metrics


def evaluate(model, data, epoch, args, tb_writer=None):
    metrics = {}
    if not is_master(args):
        return metrics
    device = torch.device(args.device)
    model.eval()

    # Compute zero-shot classification metrics (Top-1, Top-5, Top-10)
    zero_shot_metrics = zero_shot_eval(model, data, epoch, args)
    metrics.update(zero_shot_metrics)
    
    # Log zero-shot metrics
    if 'imagenet-zeroshot-val-top1' in metrics:
        logging.info(f'=== Student Model Zero-shot Classification Epoch {epoch} ===')
        logging.info(f'Top-1: {metrics["imagenet-zeroshot-val-top1"]:.4f}, '
                    f'Top-5: {metrics["imagenet-zeroshot-val-top5"]:.4f}, '
                    f'Top-10: {metrics["imagenet-zeroshot-val-top10"]:.4f}')
    

    autocast = get_autocast(args.precision)
    cast_dtype = get_cast_dtype(args.precision)

    # Evaluate on validation datasets
    val_datasets = ['val', 'flickr30k-val']
    for val_key in val_datasets:
        if val_key in data and (args.val_frequency and ((epoch % args.val_frequency) == 0 or epoch == args.epochs)):
            dataloader = data[val_key].dataloader
            num_samples = 0
            samples_per_val = dataloader.num_samples

            # Debug: Check dataset size
            logging.info(f">>> Start evaluating {val_key} - Dataset size: {len(data[val_key].dataloader.dataset)}")
            logging.info(f">>> Dataloader num_samples: {samples_per_val}")
            logging.info(f">>> Number of batches: {len(dataloader)}")

            # FIXME this does not scale past small eval datasets
            # all_image_features @ all_text_features will blow up memory and compute very quickly
            # Limit validation to prevent OOM: use max_val_samples to limit memory usage
            max_val_samples = getattr(args, 'max_val_samples', 10000)  # Default: 10k samples max
            cumulative_loss = 0.0
            all_image_features, all_text_features = [], []
            with torch.no_grad():
                num_batches = 0
                total_samples_collected = 0
                for i, batch in enumerate(dataloader):
                    # Limit validation samples to prevent OOM
                    if total_samples_collected >= max_val_samples:
                        logging.info(f">>> Reached max_val_samples limit ({max_val_samples}), stopping validation early")
                        break
                    
                    num_batches += 1
                    images, texts = batch
                    images = images.to(device=device, dtype=cast_dtype, non_blocking=True)
                    texts = texts.to(device=device, non_blocking=True)

                    with autocast():
                        image_features, text_features, logit_scale = model(images, texts)
                        logit_scale = logit_scale.mean()
                        logits_per_image = logit_scale * image_features @ text_features.t()
                        logits_per_text = logits_per_image.t()

                        batch_size = images.shape[0]
                        labels = torch.arange(batch_size, device=device).long()
                        total_loss = (
                            F.cross_entropy(logits_per_image, labels) +
                            F.cross_entropy(logits_per_text, labels)
                        ) / 2

                    cumulative_loss += total_loss * batch_size
                    num_samples += batch_size
                    
                    # Only accumulate features if we haven't reached the limit
                    remaining_samples = max_val_samples - total_samples_collected
                    if remaining_samples > 0:
                        # Take only the samples we need
                        take_samples = min(batch_size, remaining_samples)
                        all_image_features.append(image_features[:take_samples].cpu())
                        all_text_features.append(text_features[:take_samples].cpu())
                        total_samples_collected += take_samples
                    
                    if is_master(args) and (i % 100) == 0:
                        logging.info(
                            f"Eval Epoch: {epoch} [{val_key}] [{num_samples} / {samples_per_val}]\t"
                            f"Loss: {cumulative_loss / num_samples:.6f}\t"
                            f"Collected: {total_samples_collected}/{max_val_samples}")

                # Debug: Check collected features
                logging.info(f">>> Total batches processed: {num_batches}")
                logging.info(f">>> Collected image features: {len(all_image_features)} batches")
                logging.info(f">>> Total samples collected: {total_samples_collected}")
                
                if len(all_image_features) == 0:
                    logging.error(f">>> ERROR: No image features collected for {val_key}! Skipping evaluation.")
                    continue

                # Concatenate features and compute metrics
                try:
                    val_metrics = get_metrics(
                        image_features=torch.cat(all_image_features),
                        text_features=torch.cat(all_text_features),
                        logit_scale=logit_scale.cpu(),
                    )
                except RuntimeError as e:
                    logging.error(f">>> ERROR: Failed to compute metrics (likely OOM): {e}")
                    logging.error(f">>> Collected {total_samples_collected} samples, but failed to concatenate/compute")
                    # Use a smaller sample for metrics
                    if len(all_image_features) > 0:
                        # Use only first batch for metrics
                        val_metrics = get_metrics(
                            image_features=all_image_features[0],
                            text_features=all_text_features[0],
                            logit_scale=logit_scale.cpu(),
                        )
                        logging.warning(f">>> Using reduced sample size for metrics computation")
                    else:
                        continue
                loss = cumulative_loss / num_samples
                # Add prefix to metrics to distinguish different validation sets
                prefix = val_key.replace('-', '_')
                prefixed_metrics = {f"{prefix}_{k}": v for k, v in val_metrics.items()}
                prefixed_metrics[f"{prefix}_loss"] = loss.item()
                prefixed_metrics[f"{prefix}_num_samples"] = num_samples
                metrics.update(prefixed_metrics)

    if not metrics:
        return metrics

    logging.info(
        f"Eval Epoch: {epoch} "
        + "\t".join([f"{k}: {round(v, 4):.4f}" for k, v in metrics.items()])
    )

    if args.save_logs:
        for name, val in metrics.items():
            if tb_writer is not None:
                tb_writer.add_scalar(f"val/{name}", val, epoch)

        with open(os.path.join(args.checkpoint_path, "results.jsonl"), "a+") as f:
            f.write(json.dumps(metrics))
            f.write("\n")

    if args.wandb:
        assert wandb is not None, 'Please install wandb.'
        for name, val in metrics.items():
            wandb.log({f"val/{name}": val, 'epoch': epoch})

    return metrics


def get_metrics(image_features, text_features, logit_scale):
    metrics = {}
    logits_per_image = (logit_scale * image_features @ text_features.t()).detach().cpu()
    logits_per_text = logits_per_image.t().detach().cpu()

    logits = {"image_to_text": logits_per_image, "text_to_image": logits_per_text}
    ground_truth = torch.arange(len(text_features)).view(-1, 1)

    for name, logit in logits.items():
        ranking = torch.argsort(logit, descending=True)
        preds = torch.where(ranking == ground_truth)[1]
        preds = preds.detach().cpu().numpy()
        metrics[f"{name}_mean_rank"] = preds.mean() + 1
        metrics[f"{name}_median_rank"] = np.floor(np.median(preds)) + 1
        for k in [1, 5, 10]:
            metrics[f"{name}_R@{k}"] = np.mean(preds < k)

    return metrics


