"""
Logging Utilities for MemPrivacy-preserving

This module provides logging utilities for the project, including
contextual logging and error handling.
"""

import logging
import sys
from typing import Optional, Dict, Any
from datetime import datetime
import os


def setup_logger(
    name: str = 'MemPrivacy',
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    format_string: Optional[str] = None
) -> logging.Logger:
    """
    Set up a logger with specified configuration.
    
    Args:
        name: Logger name
        level: Logging level
        log_file: Optional log file path
        format_string: Optional custom format string
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Remove existing handlers to avoid duplicates
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Default format string
    if format_string is None:
        format_string = (
            '%(asctime)s - %(name)s - %(levelname)s - '
            '%(filename)s:%(lineno)d - %(message)s'
        )
    
    formatter = logging.Formatter(format_string)
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (if specified)
    if log_file is not None:
        # Create logs directory if it doesn't exist
        log_dir = os.path.dirname(log_file)
        if log_dir and not os.path.exists(log_dir):
            os.makedirs(log_dir)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_logger(name: str = 'MemPrivacy') -> logging.Logger:
    """
    Get an existing logger or create a new one.
    
    Args:
        name: Logger name
        
    Returns:
        Logger instance
    """
    logger = logging.getLogger(name)
    
    # If logger has no handlers, set it up with default configuration
    if not logger.handlers:
        logger = setup_logger(name)
    
    return logger


class ContextualLogger:
    """
    Contextual logger that captures additional context information.
    """
    
    def __init__(self, logger: logging.Logger, context: Optional[Dict[str, Any]] = None):
        """
        Initialize contextual logger.
        
        Args:
            logger: Base logger instance
            context: Optional context dictionary
        """
        self.logger = logger
        self.context = context or {}
    
    def _format_message(self, message: str) -> str:
        """
        Format message with context information.
        
        Args:
            message: Original message
            
        Returns:
            Formatted message with context
        """
        if not self.context:
            return message
        
        context_str = ', '.join([f"{k}={v}" for k, v in self.context.items()])
        return f"[{context_str}] {message}"
    
    def debug(self, message: str) -> None:
        """Log debug message with context."""
        self.logger.debug(self._format_message(message))
    
    def info(self, message: str) -> None:
        """Log info message with context."""
        self.logger.info(self._format_message(message))
    
    def warning(self, message: str) -> None:
        """Log warning message with context."""
        self.logger.warning(self._format_message(message))
    
    def error(self, message: str) -> None:
        """Log error message with context."""
        self.logger.error(self._format_message(message))
    
    def critical(self, message: str) -> None:
        """Log critical message with context."""
        self.logger.critical(self._format_message(message))
    
    def add_context(self, key: str, value: Any) -> None:
        """
        Add context information.
        
        Args:
            key: Context key
            value: Context value
        """
        self.context[key] = value
    
    def remove_context(self, key: str) -> None:
        """
        Remove context information.
        
        Args:
            key: Context key to remove
        """
        self.context.pop(key, None)
    
    def clear_context(self) -> None:
        """Clear all context information."""
        self.context.clear()


def log_experiment_start(
    experiment_name: str,
    config: Dict[str, Any],
    logger: Optional[logging.Logger] = None
) -> None:
    """
    Log experiment start with configuration.
    
    Args:
        experiment_name: Name of the experiment
        config: Experiment configuration
        logger: Optional logger instance
    """
    if logger is None:
        logger = get_logger()
    
    logger.info(f"Starting experiment: {experiment_name}")
    logger.info(f"Configuration: {config}")


def log_experiment_end(
    experiment_name: str,
    results: Dict[str, Any],
    logger: Optional[logging.Logger] = None
) -> None:
    """
    Log experiment end with results.
    
    Args:
        experiment_name: Name of the experiment
        results: Experiment results
        logger: Optional logger instance
    """
    if logger is None:
        logger = get_logger()
    
    logger.info(f"Completed experiment: {experiment_name}")
    logger.info(f"Results: {results}")


def log_model_info(
    model: Any,
    model_name: str,
    logger: Optional[logging.Logger] = None
) -> None:
    """
    Log model information.
    
    Args:
        model: Model instance
        model_name: Name of the model
        logger: Optional logger instance
    """
    if logger is None:
        logger = get_logger()
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    logger.info(f"Model: {model_name}")
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    logger.info(f"Model device: {next(model.parameters()).device}")


def log_training_progress(
    epoch: int,
    total_epochs: int,
    train_loss: float,
    val_loss: Optional[float] = None,
    val_accuracy: Optional[float] = None,
    logger: Optional[logging.Logger] = None
) -> None:
    """
    Log training progress.
    
    Args:
        epoch: Current epoch
        total_epochs: Total number of epochs
        train_loss: Training loss
        val_loss: Optional validation loss
        val_accuracy: Optional validation accuracy
        logger: Optional logger instance
    """
    if logger is None:
        logger = get_logger()
    
    progress = f"Epoch {epoch}/{total_epochs}"
    loss_info = f"Train Loss: {train_loss:.4f}"
    
    if val_loss is not None:
        loss_info += f", Val Loss: {val_loss:.4f}"
    
    if val_accuracy is not None:
        loss_info += f", Val Accuracy: {val_accuracy:.4f}"
    
    logger.info(f"{progress} - {loss_info}")















