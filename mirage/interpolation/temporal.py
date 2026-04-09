"""
Temporal smoothing and post-processing for interpolated frames.

Applies gaussian temporal filtering to reduce residual flicker
and jitter that can occur between interpolated frame segments.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)


class TemporalSmoother:
    """Reduces temporal flicker in interpolated frame sequences.

    Uses a weighted gaussian kernel over a sliding window to smooth
    pixel intensity variations across consecutive frames. This reduces
    the 'shimmer' artifact common in frame interpolation outputs.

    Args:
        kernel_size: Temporal window size (must be odd). Larger values
            produce smoother results but can reduce sharpness of motion.
        sigma: Gaussian kernel standard deviation. Controls smoothing
            strength. Higher sigma = more aggressive smoothing.
        device: Torch device for computation.
    """

    def __init__(
        self,
        kernel_size: int = 5,
        sigma: float = 1.0,
        device: str = "cpu",
    ) -> None:
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd, got %d" % kernel_size)

        self.kernel_size = kernel_size
        self.sigma = sigma
        self.device = torch.device(device)

        # Precompute 1D gaussian kernel
        self.kernel = self._build_kernel()

    def _build_kernel(self) -> torch.Tensor:
        """Build normalized 1D gaussian kernel."""
        half = self.kernel_size // 2
        x = torch.arange(-half, half + 1, dtype=torch.float32)
        kernel = torch.exp(-0.5 * (x / self.sigma) ** 2)
        kernel = kernel / kernel.sum()
        return kernel.to(self.device)

    @torch.inference_mode()
    def smooth(self, frames: list[torch.Tensor]) -> list[torch.Tensor]:
        """Apply temporal smoothing to a frame sequence.

        Convolves each pixel's temporal trajectory with a gaussian
        kernel to reduce high-frequency flicker.

        Args:
            frames: List of [1, 3, H, W] tensors in [0, 1] range.

        Returns:
            Smoothed frame list with same dimensions.
        """
        if len(frames) <= self.kernel_size:
            logger.debug(
                "Sequence too short for smoothing (%d frames, kernel=%d)",
                len(frames),
                self.kernel_size,
            )
            return frames

        logger.info(
            "Applying temporal smoothing: %d frames, kernel=%d, sigma=%.1f",
            len(frames),
            self.kernel_size,
            self.sigma,
        )

        # Stack into [T, 3, H, W]
        stacked = torch.cat(frames, dim=0)
        T, C, H, W = stacked.shape

        # Reshape to [C*H*W, 1, T] for 1D convolution along time axis
        flat = stacked.permute(1, 2, 3, 0).reshape(-1, 1, T)

        # Pad temporally (reflect) to preserve sequence length
        pad = self.kernel_size // 2
        padded = torch.nn.functional.pad(flat, (pad, pad), mode="reflect")

        # Apply 1D gaussian convolution
        kernel = self.kernel.reshape(1, 1, -1)
        smoothed = torch.nn.functional.conv1d(padded, kernel)

        # Reshape back to [T, C, H, W]
        smoothed = smoothed.reshape(C, H, W, T).permute(3, 0, 1, 2)

        # Clamp and split back to list
        smoothed = smoothed.clamp(0, 1)
        result = [smoothed[i : i + 1] for i in range(T)]

        logger.debug("Temporal smoothing complete")
        return result

    def smooth_from_directory(
        self, frame_dir: str | Path, output_dir: str | Path | None = None
    ) -> Path:
        """Load frames from disk, smooth, and save.

        Args:
            frame_dir: Directory containing sequentially named PNG frames.
            output_dir: Output directory. If None, overwrites in-place.

        Returns:
            Path to directory with smoothed frames.
        """
        from PIL import Image

        frame_dir = Path(frame_dir)
        output_dir = Path(output_dir) if output_dir else frame_dir
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load all frames
        frame_paths = sorted(frame_dir.glob("frame_*.png"))
        if not frame_paths:
            logger.warning("No frames found in %s", frame_dir)
            return output_dir

        frames = []
        for p in frame_paths:
            img = Image.open(p).convert("RGB")
            arr = np.array(img).astype(np.float32) / 255.0
            tensor = (
                torch.from_numpy(arr)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(self.device)
            )
            frames.append(tensor)

        # Smooth
        smoothed = self.smooth(frames)

        # Save
        for i, frame in enumerate(smoothed):
            arr = (
                frame.squeeze(0)
                .clamp(0, 1)
                .mul(255)
                .byte()
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )
            Image.fromarray(arr).save(output_dir / f"frame_{i:05d}.png")

        logger.info("Saved %d smoothed frames to %s", len(smoothed), output_dir)
        return output_dir
