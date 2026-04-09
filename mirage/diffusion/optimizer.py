"""
Inference optimization utilities for Stable Diffusion.

Provides CUDA stream batching, FP16 execution, torch.compile,
and xformers memory-efficient attention configuration.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from diffusers import StableDiffusionPipeline

logger = logging.getLogger(__name__)


@dataclass
class OptimizationStats:
    """Tracks performance metrics for inference optimization."""

    fp16_enabled: bool = False
    xformers_enabled: bool = False
    torch_compile_enabled: bool = False
    cuda_streams_active: int = 0
    peak_memory_mb: float = 0.0
    total_inference_time_sec: float = 0.0
    batches_processed: int = 0

    @property
    def avg_batch_time_sec(self) -> float:
        if self.batches_processed == 0:
            return 0.0
        return self.total_inference_time_sec / self.batches_processed


@dataclass
class CUDAStreamPool:
    """Manages a pool of CUDA streams for overlapping compute.

    Each stream allows independent kernel execution, enabling
    overlap of memory transfers and computation across batches.
    """

    num_streams: int = 2
    _streams: list[torch.cuda.Stream] = field(default_factory=list)

    def __post_init__(self) -> None:
        if torch.cuda.is_available():
            self._streams = [
                torch.cuda.Stream() for _ in range(self.num_streams)
            ]
            logger.info("Initialized %d CUDA streams", self.num_streams)
        else:
            logger.warning("CUDA not available — stream pool disabled")

    def get_stream(self, index: int) -> torch.cuda.Stream | None:
        """Get stream by index (round-robin)."""
        if not self._streams:
            return None
        return self._streams[index % len(self._streams)]

    def synchronize_all(self) -> None:
        """Wait for all streams to complete."""
        for stream in self._streams:
            stream.synchronize()


class InferenceOptimizer:
    """Configures and applies inference optimizations to an SD pipeline.

    Optimizations applied (in order):
    1. FP16 dtype conversion — halves memory bandwidth
    2. xformers memory-efficient attention — reduces VRAM usage
    3. torch.compile on UNet — kernel fusion and optimization
    4. CUDA stream pool — overlapping compute across batches
    5. VAE slicing — enables larger batch sizes

    Args:
        fp16: Enable FP16 execution.
        compile_unet: Apply torch.compile to UNet.
        use_xformers: Enable xformers memory-efficient attention.
        num_cuda_streams: Number of CUDA streams in the pool.
        enable_vae_slicing: Enable VAE decode slicing for memory savings.
    """

    def __init__(
        self,
        fp16: bool = True,
        compile_unet: bool = True,
        use_xformers: bool = True,
        num_cuda_streams: int = 2,
        enable_vae_slicing: bool = True,
    ) -> None:
        self.fp16 = fp16
        self.compile_unet = compile_unet
        self.use_xformers = use_xformers
        self.num_cuda_streams = num_cuda_streams
        self.enable_vae_slicing = enable_vae_slicing
        self.stats = OptimizationStats()
        self.stream_pool: CUDAStreamPool | None = None

    def optimize(self, pipe: StableDiffusionPipeline) -> StableDiffusionPipeline:
        """Apply all configured optimizations to the pipeline.

        Args:
            pipe: HuggingFace StableDiffusionPipeline instance.

        Returns:
            Optimized pipeline (modified in-place and returned).
        """
        device = pipe.device

        # FP16 conversion
        if self.fp16 and device.type == "cuda":
            pipe = pipe.to(torch.float16)
            self.stats.fp16_enabled = True
            logger.info("FP16 execution enabled")

        # xformers memory-efficient attention
        if self.use_xformers:
            try:
                pipe.enable_xformers_memory_efficient_attention()
                self.stats.xformers_enabled = True
                logger.info("xformers memory-efficient attention enabled")
            except (ImportError, ModuleNotFoundError):
                logger.warning(
                    "xformers not available — falling back to default attention"
                )

        # VAE slicing for memory efficiency
        if self.enable_vae_slicing:
            pipe.enable_vae_slicing()
            logger.info("VAE slicing enabled")

        # torch.compile on UNet
        if self.compile_unet and hasattr(torch, "compile"):
            try:
                pipe.unet = torch.compile(
                    pipe.unet,
                    mode="reduce-overhead",
                    fullgraph=False,
                )
                self.stats.torch_compile_enabled = True
                logger.info("torch.compile applied to UNet (reduce-overhead mode)")
            except Exception as e:
                logger.warning("torch.compile failed: %s", e)

        # CUDA stream pool
        if device.type == "cuda":
            self.stream_pool = CUDAStreamPool(num_streams=self.num_cuda_streams)
            self.stats.cuda_streams_active = self.num_cuda_streams

        return pipe

    def get_dtype(self) -> torch.dtype:
        """Return the appropriate dtype based on optimization config."""
        if self.fp16 and torch.cuda.is_available():
            return torch.float16
        return torch.float32

    def log_memory_stats(self) -> None:
        """Log current GPU memory usage."""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**2
            reserved = torch.cuda.memory_reserved() / 1024**2
            self.stats.peak_memory_mb = max(
                self.stats.peak_memory_mb, allocated
            )
            logger.info(
                "GPU memory: %.1f MB allocated, %.1f MB reserved (peak: %.1f MB)",
                allocated,
                reserved,
                self.stats.peak_memory_mb,
            )
