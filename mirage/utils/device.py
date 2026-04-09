"""
GPU/CPU device detection and management utilities.

Provides consistent device selection across all pipeline modules
with graceful fallback from CUDA to CPU.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

_device_cache: torch.device | None = None


def get_device(force_cpu: bool = False) -> torch.device:
    """Detect and return the best available compute device.

    Selection priority:
    1. MIRAGE_DEVICE env var (explicit override)
    2. CUDA if available
    3. MPS (Apple Silicon) if available
    4. CPU fallback

    Args:
        force_cpu: Force CPU even if GPU is available.

    Returns:
        torch.device instance.
    """
    global _device_cache

    if _device_cache is not None and not force_cpu:
        return _device_cache

    env_device = os.getenv("MIRAGE_DEVICE", "").strip().lower()
    if env_device:
        device = torch.device(env_device)
        logger.info("Device override from MIRAGE_DEVICE: %s", device)
        _device_cache = device
        return device

    if force_cpu:
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_mem / 1024**3
        logger.info("CUDA device: %s (%.1f GB VRAM)", gpu_name, gpu_mem)
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("MPS device (Apple Silicon)")
    else:
        device = torch.device("cpu")
        logger.info("No GPU detected — using CPU")

    _device_cache = device
    return device


def get_gpu_memory_info() -> dict[str, float]:
    """Get current GPU memory usage in MB.

    Returns:
        Dict with 'allocated', 'reserved', and 'total' keys.
        All zeros if CUDA is not available.
    """
    if not torch.cuda.is_available():
        return {"allocated": 0.0, "reserved": 0.0, "total": 0.0}

    return {
        "allocated": torch.cuda.memory_allocated() / 1024**2,
        "reserved": torch.cuda.memory_reserved() / 1024**2,
        "total": torch.cuda.get_device_properties(0).total_mem / 1024**2,
    }


def clear_gpu_cache() -> None:
    """Free unused GPU memory."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        logger.debug("GPU cache cleared")
