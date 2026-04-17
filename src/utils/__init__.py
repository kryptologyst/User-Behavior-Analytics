"""Utility functions for User Behavior Analytics."""

import hashlib
import logging
import random
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf


def setup_logging(config: DictConfig) -> logging.Logger:
    """Set up logging configuration.
    
    Args:
        config: Configuration object containing logging settings
        
    Returns:
        Configured logger instance
    """
    logging.basicConfig(
        level=getattr(logging, config.logging.level),
        format=config.logging.format,
        handlers=[
            logging.FileHandler(config.logging.file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_preference: str = "auto") -> torch.device:
    """Get the best available device for computation.
    
    Args:
        device_preference: Preferred device type ("auto", "cpu", "cuda", "mps")
        
    Returns:
        PyTorch device object
    """
    if device_preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    else:
        return torch.device(device_preference)


def hash_identifier(identifier: str, salt: str = "uba_salt") -> str:
    """Hash an identifier for privacy protection.
    
    Args:
        identifier: Original identifier to hash
        salt: Salt for hashing
        
    Returns:
        Hashed identifier
    """
    return hashlib.sha256(f"{identifier}{salt}".encode()).hexdigest()[:16]


def anonymize_ip(ip_address: str) -> str:
    """Anonymize IP address by masking the last octet.
    
    Args:
        ip_address: Original IP address
        
    Returns:
        Anonymized IP address
    """
    parts = ip_address.split(".")
    if len(parts) == 4:
        return f"{parts[0]}.{parts[1]}.{parts[2]}.xxx"
    return "xxx.xxx.xxx.xxx"


def get_current_timestamp() -> datetime:
    """Get current timestamp in UTC.
    
    Returns:
        Current UTC datetime
    """
    return datetime.now(timezone.utc)


def load_config(config_path: str) -> DictConfig:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration object
    """
    return OmegaConf.load(config_path)


def merge_configs(*configs: DictConfig) -> DictConfig:
    """Merge multiple configuration objects.
    
    Args:
        *configs: Configuration objects to merge
        
    Returns:
        Merged configuration object
    """
    return OmegaConf.merge(*configs)


def validate_config(config: DictConfig) -> bool:
    """Validate configuration object.
    
    Args:
        config: Configuration object to validate
        
    Returns:
        True if configuration is valid
    """
    required_keys = ["system", "model", "data"]
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Missing required configuration key: {key}")
    return True


def format_duration(seconds: float) -> str:
    """Format duration in seconds to human-readable string.
    
    Args:
        seconds: Duration in seconds
        
    Returns:
        Formatted duration string
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        return f"{seconds/60:.1f}m"
    else:
        return f"{seconds/3600:.1f}h"


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safely divide two numbers, returning default if denominator is zero.
    
    Args:
        numerator: Numerator value
        denominator: Denominator value
        default: Default value if division by zero
        
    Returns:
        Division result or default value
    """
    return numerator / denominator if denominator != 0 else default


def calculate_percentile(values: List[float], percentile: float) -> float:
    """Calculate percentile of a list of values.
    
    Args:
        values: List of numeric values
        percentile: Percentile to calculate (0-100)
        
    Returns:
        Percentile value
    """
    return np.percentile(values, percentile)


def detect_outliers_iqr(values: List[float], factor: float = 1.5) -> List[bool]:
    """Detect outliers using IQR method.
    
    Args:
        values: List of numeric values
        factor: IQR factor for outlier detection
        
    Returns:
        List of boolean values indicating outliers
    """
    q1 = np.percentile(values, 25)
    q3 = np.percentile(values, 75)
    iqr = q3 - q1
    lower_bound = q1 - factor * iqr
    upper_bound = q3 + factor * iqr
    return [v < lower_bound or v > upper_bound for v in values]


class Timer:
    """Context manager for timing code execution."""
    
    def __init__(self, name: str = "Operation"):
        """Initialize timer.
        
        Args:
            name: Name of the operation being timed
        """
        self.name = name
        self.start_time = None
        self.end_time = None
    
    def __enter__(self):
        """Start timing."""
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """End timing and log result."""
        self.end_time = time.time()
        duration = self.end_time - self.start_time
        logging.info(f"{self.name} completed in {format_duration(duration)}")
    
    @property
    def elapsed(self) -> float:
        """Get elapsed time in seconds."""
        if self.start_time is None:
            return 0.0
        end_time = self.end_time or time.time()
        return end_time - self.start_time
