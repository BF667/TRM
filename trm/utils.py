"""
Utility Functions for TRM

Helper functions for device management, logging, and common operations.
"""

import os
import sys
import time
import math
import json
from typing import Optional, Dict, Any, List, Union
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn


def set_seed(seed: int = 42) -> None:
    """
    Set random seed for reproducibility across all libraries.
    
    Args:
        seed: Random seed value (default: 42)
    """
    import random
    import numpy as np
    
    # Python random
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch CPU
    torch.manual_seed(seed)
    
    # PyTorch GPU (all available)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        # For deterministic convolution algorithms
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # Apple MPS
    if hasattr(torch.backends, "mps"):
        torch.backends.mps.deterministic = True


def get_device(device_str: str = "auto") -> torch.device:
    """
    Get the best available device for training.
    
    Args:
        device_str: Device specification ('auto', 'cuda', 'cpu', 'mps')
        
    Returns:
        torch.device object
    """
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    else:
        device = torch.device(device_str)
        if device.type == "cuda" and not torch.cuda.is_available():
            print("Warning: CUDA requested but not available, falling back to CPU")
            return torch.device("cpu")
        if device.type == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            print("Warning: MPS requested but not available, falling back to CPU")
            return torch.device("cpu")
        return device


def get_gpu_info() -> Dict[str, Any]:
    """
    Get information about available GPUs.
    
    Returns:
        Dictionary containing GPU information
    """
    info = {
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": 0,
        "gpus": [],
    }
    
    if torch.cuda.is_available():
        info["gpu_count"] = torch.cuda.device_count()
        
        for i in range(torch.cuda.device_count()):
            gpu_info = {
                "id": i,
                "name": torch.cuda.get_device_name(i),
                "memory_total_gb": torch.cuda.get_device_properties(i).total_mem / (1024**3),
                "memory_allocated_gb": torch.cuda.memory_allocated(i) / (1024**3),
                "memory_reserved_gb": torch.cuda.memory_reserved(i) / (1024**3),
                "capability": f"{torch.cuda.get_device_capability(i)[0]}.{torch.cuda.get_device_capability(i)[1]}",
            }
            info["gpus"].append(gpu_info)
    
    return info


def print_gpu_info() -> None:
    """Print GPU information in a readable format."""
    info = get_gpu_info()
    
    print("\n" + "=" * 50)
    print("GPU Information")
    print("=" * 50)
    print(f"CUDA Available: {info['cuda_available']}")
    print(f"GPU Count:      {info['gpu_count']}")
    
    for gpu in info["gpus"]:
        print(f"\nGPU {gpu['id']}:")
        print(f"  Name:             {gpu['name']}")
        print(f"  Memory Total:     {gpu['memory_total_gb']:.2f} GB")
        print(f"  Memory Allocated: {gpu['memory_allocated_gb']:.2f} GB")
        print(f"  Compute Capability: {gpu['capability']}")
    
    print("=" * 50 + "\n")


def count_parameters(model: nn.Module, only_trainable: bool = False) -> int:
    """
    Count parameters in a model.
    
    Args:
        model: PyTorch model
        only_trainable: Only count trainable parameters
        
    Returns:
        Number of parameters
    """
    if only_trainable:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def format_size(num_parameters: int) -> str:
    """
    Format parameter count as human-readable string.
    
    Args:
        num_parameters: Number of parameters
        
    Returns:
        Formatted string (e.g., "124.5M", "1.2B")
    """
    if num_parameters >= 1e9:
        return f"{num_parameters / 1e9:.2f}B"
    elif num_parameters >= 1e6:
        return f"{num_parameters / 1e6:.2f}M"
    elif num_parameters >= 1e3:
        return f"{num_parameters / 1e3:.2f}K"
    else:
        return str(num_parameters)


def format_time(seconds: float) -> str:
    """
    Format time duration as human-readable string.
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted string (e.g., "1h 23m 45s")
    """
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        minutes = seconds // 60
        secs = seconds % 60
        return f"{minutes:.0f}m {secs:.0f}s"
    else:
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        return f"{hours:.0f}h {minutes:.0f}m"


def format_memory(bytes_size: float) -> str:
    """
    Format memory size as human-readable string.
    
    Args:
        bytes_size: Size in bytes
        
    Returns:
        Formatted string (e.g., "4.5 GB", "256 MB")
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_size < 1024.0:
            return f"{bytes_size:.2f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.2f} PB"


class ProgressTracker:
    """
    Simple progress tracker for training loops.
    
    Example:
        >>> tracker = ProgressTracker(total=1000, desc="Training")
        >>> tracker.update(100)
        >>> tracker.print_progress()
    """
    
    def __init__(self, total: int, desc: str = "Progress"):
        """
        Initialize progress tracker.
        
        Args:
            total: Total number of steps/items
            desc: Description for display
        """
        self.total = total
        self.desc = desc
        self.current = 0
        self.start_time = time.time()
        self.last_update_time = time.time()
        self.last_update_current = 0
    
    def update(self, n: int = 1) -> None:
        """Update progress by n items."""
        self.current += n
        now = time.time()
        
        # Update speed calculation
        dt = now - self.last_update_time
        if dt > 0:
            self.speed = (self.current - self.last_update_current) / dt
        
        self.last_update_time = now
        self.last_update_current = self.current
    
    def get_eta(self) -> float:
        """Get estimated time remaining in seconds."""
        if self.current == 0:
            return 0.0
        
        elapsed = time.time() - self.start_time
        rate = self.current / elapsed
        
        if rate == 0:
            return float('inf')
        
        remaining = self.total - self.current
        return remaining / rate
    
    def get_speed(self) -> float:
        """Get current processing speed (items/second)."""
        return getattr(self, 'speed', 0.0)
    
    def print_progress(self) -> None:
        """Print current progress to console."""
        percent = (self.current / self.total) * 100
        eta = format_time(self.get_eta())
        speed = self.get_speed()
        
        bar_length = 40
        filled = int(bar_length * self.current / self.total)
        bar = '=' * filled + '-' * (bar_length - filled)
        
        print(
            f"\r{self.desc}: [{bar}] "
            f"{percent:.1f}% ({self.current}/{self.total}) "
            f"| ETA: {eta} | {speed:.1f} it/s",
            end="",
            flush=True,
        )
        
        if self.current >= self.total:
            print()  # New line when complete


class Logger:
    """
    Simple logger that writes to both console and file.
    
    Example:
        >>> logger = Logger("training.log")
        >>> logger.info("Training started")
        >>> logger.log_metrics({"loss": 0.5, "accuracy": 0.9})
    """
    
    def __init__(
        self,
        log_file: Optional[str] = None,
        log_level: str = "INFO",
    ):
        """
        Initialize logger.
        
        Args:
            log_file: Path to log file (optional)
            log_level: Minimum log level ('DEBUG', 'INFO', 'WARNING', 'ERROR')
        """
        self.log_file = log_file
        self.log_level = log_level.upper()
        self.history: List[Dict[str, Any]] = []
        
        levels = {"DEBUG": 0, "INFO": 1, "WARNING": 2, "ERROR": 3}
        self.level_value = levels.get(self.log_level, 1)
        
        if log_file:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
    
    def _log(self, level: str, message: str) -> None:
        """Internal logging method."""
        levels = {"DEBUG": 0, "INFO": 1, "WARNING": 2, "ERROR": 3}
        level_value = levels.get(level, 1)
        
        if level_value < self.level_value:
            return
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        formatted = f"[{timestamp}] [{level}] {message}"
        
        print(formatted)
        
        if self.log_file:
            with open(self.log_file, 'a') as f:
                f.write(formatted + '\n')
        
        # Store in history
        self.history.append({
            "timestamp": timestamp,
            "level": level,
            "message": message,
        })
    
    def debug(self, message: str) -> None:
        """Log debug message."""
        self._log("DEBUG", message)
    
    def info(self, message: str) -> None:
        """Log info message."""
        self._log("INFO", message)
    
    def warning(self, message: str) -> None:
        """Log warning message."""
        self._log("WARNING", message)
    
    def error(self, message: str) -> None:
        """Log error message."""
        self._log("ERROR", message)
    
    def log_metrics(self, metrics: Dict[str, Any], step: Optional[int] = None) -> None:
        """
        Log metrics dictionary.
        
        Args:
            metrics: Dictionary of metric names and values
            step: Optional step number
        """
        parts = [f"{k}={v}" for k, v in metrics.items()]
        if step is not None:
            parts.insert(0, f"step={step}")
        
        message = "Metrics: " + " | ".join(parts)
        self.info(message)
    
    def save_history(self, path: str) -> None:
        """Save log history to JSON file."""
        with open(path, 'w') as f:
            json.dump(self.history, f, indent=2)


def estimate_training_time(
    num_samples: int,
    batch_size: int,
    epochs: int,
    estimated_samples_per_second: float = 100.0,
) -> Dict[str, Any]:
    """
    Estimate training time based on configuration.
    
    Args:
        num_samples: Number of training samples
        batch_size: Batch size per GPU
        epochs: Number of epochs
        estimated_samples_per_second: Estimated throughput (samples/sec/GPU)
        
    Returns:
        Dictionary with time estimates
    """
    steps_per_epoch = math.ceil(num_samples / batch_size)
    total_steps = steps_per_epoch * epochs
    
    epoch_time_seconds = num_samples / estimated_samples_per_second
    total_time_seconds = epoch_time_seconds * epochs
    
    return {
        "samples_per_epoch": num_samples,
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total_steps,
        "estimated_epoch_time": format_time(epoch_time_seconds),
        "estimated_total_time": format_time(total_time_seconds),
        "epoch_time_seconds": epoch_time_seconds,
        "total_time_seconds": total_time_seconds,
    }


def check_dependencies() -> Dict[str, bool]:
    """
    Check if required dependencies are installed.
    
    Returns:
        Dictionary mapping package names to availability status
    """
    packages = {
        "torch": ("torch", "PyTorch"),
        "transformers": ("transformers", "HuggingFace Transformers"),
        "datasets": ("datasets", "HuggingFace Datasets", False),  # Optional
        "wandb": ("wandb", "Weights & Biases", False),  # Optional
        "numpy": ("numpy", "NumPy"),
        "pyyaml": ("yaml", "PyYAML"),
    }
    
    results = {}
    
    for key, (import_name, display_name, *rest) in packages.items():
        required = rest[0] if rest else True
        try:
            __import__(import_name)
            results[key] = {"available": True, "required": required, "name": display_name}
        except ImportError:
            results[key] = {"available": False, "required": required, "name": display_name}
    
    return results


def print_dependency_check() -> None:
    """Print dependency check results."""
    deps = check_dependencies()
    
    print("\n" + "=" * 50)
    print("Dependency Check")
    print("=" * 50)
    
    all_ok = True
    for key, info in deps.items():
        status = "✓" if info["available"] else "✗"
        required = "(required)" if info["required"] else "(optional)"
        print(f"  {status} {info['name']:30s} {required}")
        
        if not info["available"] and info["required"]:
            all_ok = False
    
    print("=" * 50)
    
    if all_ok:
        print("All required dependencies are installed! ✓\n")
    else:
        print("\nMissing required dependencies. Install with:")
        print("  pip install torch transformers pyyaml numpy\n")


def clear_cuda_cache() -> None:
    """Clear CUDA cache to free GPU memory."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def get_system_info() -> Dict[str, Any]:
    """
    Get system information for debugging.
    
    Returns:
        Dictionary with system information
    """
    import platform
    
    info = {
        "python_version": platform.python_version(),
        "os": platform.system(),
        "os_version": platform.version(),
        "machine": platform.machine(),
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
    }
    
    try:
        import transformers
        info["transformers_version"] = transformers.__version__
    except ImportError:
        pass
    
    return info


def print_system_info() -> None:
    """Print system information."""
    info = get_system_info()
    
    print("\n" + "=" * 50)
    print("System Information")
    print("=" * 50)
    
    for key, value in info.items():
        if value is not None:
            print(f"  {key.replace('_', ' ').title():25s}: {value}")
    
    print("=" * 50 + "\n")
