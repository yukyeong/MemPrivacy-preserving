import numpy as np


def assign_learning_rate(optimizer, new_lr):
    for param_group in optimizer.param_groups:
        param_group["lr"] = new_lr


def _warmup_lr(base_lr, warmup_length, step):
    return base_lr * (step + 1) / warmup_length


def cosine_lr(optimizer, base_lr, warmup_length, steps, args=None):
    """
    Cosine learning rate scheduler with optional alpha weight adjustment.
    
    Args:
        optimizer: Optimizer to adjust learning rate
        base_lr: Base learning rate
        warmup_length: Number of warmup steps
        steps: Total number of steps
        args: Training arguments (optional, used for alpha weight adjustment)
    
    Returns:
        Learning rate adjuster function that also adjusts alpha weights if args is provided
    """
    def _lr_adjuster(step):
        if step < warmup_length:
            lr = _warmup_lr(base_lr, warmup_length, step)
        else:
            e = step - warmup_length
            es = steps - warmup_length
            lr = 0.5 * (1 + np.cos(np.pi * e / es)) * base_lr
        assign_learning_rate(optimizer, lr)
        
        # Adjust alpha weights based on learning rate schedule
        # This allows alpha_icl_loss and alpha_clastask_loss to be controlled by the scheduler
        if args is not None:
            # Store original alpha values if not already stored
            if not hasattr(args, '_base_alpha_icl_loss'):
                args._base_alpha_icl_loss = getattr(args, 'alpha_icl_loss', 1.0)
            if not hasattr(args, '_base_alpha_clastask_loss'):
                args._base_alpha_clastask_loss = getattr(args, 'alpha_clastask_loss', 1.0)
            
            # Normalize lr to [0, 1] range for weight adjustment
            # During warmup: lr increases from 0 to base_lr
            # After warmup: lr decreases from base_lr to 0
            lr_ratio = lr / base_lr if base_lr > 0 else 0.0
            
            # Get stored base alpha values
            base_alpha_icl = args._base_alpha_icl_loss
            base_alpha_clastask = args._base_alpha_clastask_loss
            
            # Adjust alpha weights with minimum thresholds to ensure they don't go to zero
            # For classification task loss (clastask_loss), keep it high to emphasize classification
            # IMPORTANT: Keep clastask_loss at full value to ensure task learning
            # Only adjust ICL loss based on learning rate schedule
            min_clastask_ratio = 1.0  # Keep at 100% of base value (no reduction)
            min_icl_ratio = 0.1  # Minimum 10% of base value for ICL
            
            # Clastask loss: keep at full value to ensure classification task is always emphasized
            # This is critical for maintaining model performance
            clastask_ratio = max(min_clastask_ratio, 1.0)  # Always use full value
            args.alpha_clastask_loss = base_alpha_clastask * clastask_ratio
            
            # ICL loss: can follow lr schedule but with minimum threshold
            icl_ratio = max(min_icl_ratio, lr_ratio)
            args.alpha_icl_loss = base_alpha_icl * icl_ratio
        
        return lr
    return _lr_adjuster