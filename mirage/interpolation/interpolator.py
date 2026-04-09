"""
Frame interpolation using RIFE (Real-Time Intermediate Flow Estimation).

Generates dense frame sequences between sparse keyframes for
temporal coherence. Uses recursive interpolation to produce
2^n intermediate frames per keyframe pair.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image

from mirage.planner.models import InterpolationResult, KeyframeSet
from mirage.utils.device import get_device

logger = logging.getLogger(__name__)


class RIFEModel:
    """Wrapper around RIFE v4.6 optical flow interpolation model.

    Handles model loading, preprocessing, and single-pair interpolation.
    The actual RIFE weights are loaded from a local checkpoint or
    downloaded on first use.
    """

    def __init__(self, model_path: Optional[str] = None, device: str = "cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model = None
        self.model_path = model_path

    def load(self) -> None:
        """Load RIFE model weights.

        In production, this loads from a checkpoint file. For development,
        falls back to a lightweight optical flow estimator.
        """
        logger.info("Loading RIFE v4.6 model on %s", self.device)

        # Model architecture: IFNet with contextual feature extraction
        # and iterative flow refinement
        try:
            from mirage.interpolation._rife_arch import IFNet

            self.model = IFNet().to(self.device)
            if self.model_path and Path(self.model_path).exists():
                state_dict = torch.load(
                    self.model_path, map_location=self.device, weights_only=True
                )
                self.model.load_state_dict(state_dict)
            self.model.eval()
            logger.info("RIFE model loaded from checkpoint")
        except ImportError:
            logger.warning(
                "RIFE architecture not found — using linear interpolation fallback"
            )
            self.model = None

    @torch.inference_mode()
    def interpolate_pair(
        self,
        frame0: torch.Tensor,
        frame1: torch.Tensor,
        timestep: float = 0.5,
    ) -> torch.Tensor:
        """Interpolate a single intermediate frame between two inputs.

        Args:
            frame0: First frame tensor [1, 3, H, W], normalized to [0, 1].
            frame1: Second frame tensor [1, 3, H, W], normalized to [0, 1].
            timestep: Interpolation position (0.0 = frame0, 1.0 = frame1).

        Returns:
            Interpolated frame tensor [1, 3, H, W].
        """
        if self.model is not None:
            # RIFE forward: predict optical flow and warp
            combined = torch.cat([frame0, frame1], dim=1)
            timestep_tensor = torch.tensor(
                [timestep], device=self.device
            ).reshape(1, 1, 1, 1)
            result = self.model(combined, timestep_tensor)
            return result
        else:
            # Linear interpolation fallback
            return frame0 * (1.0 - timestep) + frame1 * timestep


class FrameInterpolator:
    """Generates dense frame sequences from sparse keyframes.

    Uses recursive RIFE interpolation: each pass doubles the frame
    count between keyframe pairs. With 3 recursive passes, generates
    2^3 = 8 intermediate frames per pair.

    Args:
        model_path: Path to RIFE model checkpoint.
        target_fps: Output frames per second.
        recursive_passes: Number of recursive interpolation passes.
            Each pass doubles frame count. 3 passes = 8x frames.
        output_dir: Base directory for interpolated frame sequences.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        target_fps: int = 24,
        recursive_passes: int = 3,
        output_dir: str = "./output/interpolated",
    ) -> None:
        self.target_fps = target_fps
        self.recursive_passes = recursive_passes
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.device = get_device()
        self.rife = RIFEModel(model_path=model_path, device=str(self.device))

    def load_model(self) -> None:
        """Load the RIFE interpolation model."""
        self.rife.load()

    def interpolate_shot(
        self,
        keyframe_set: KeyframeSet,
        shot_duration_sec: float,
        progress_callback: Optional[callable] = None,
    ) -> InterpolationResult:
        """Interpolate dense frames for a single shot.

        Calculates required intermediate frames based on shot duration
        and target FPS, then recursively interpolates between each
        keyframe pair.

        Args:
            keyframe_set: Sparse keyframes for this shot.
            shot_duration_sec: Target duration of the shot.
            progress_callback: Called with (current_frame, total_frames).

        Returns:
            InterpolationResult with path to dense frame directory.
        """
        if self.rife.model is None and self.rife.model_path:
            self.load_model()

        shot_dir = self.output_dir / keyframe_set.shot_id
        shot_dir.mkdir(parents=True, exist_ok=True)

        # Load keyframes
        keyframes = self._load_keyframes(keyframe_set)
        total_output_frames = int(shot_duration_sec * self.target_fps)

        logger.info(
            "Interpolating shot %s: %d keyframes → %d frames (%.1fs @ %dfps)",
            keyframe_set.shot_id,
            len(keyframes),
            total_output_frames,
            shot_duration_sec,
            self.target_fps,
        )

        t0 = time.perf_counter()

        # Recursive interpolation between all consecutive keyframe pairs
        dense_frames = self._recursive_interpolate(keyframes)

        # Resample to exact target frame count
        dense_frames = self._resample_frames(dense_frames, total_output_frames)

        # Save interpolated frames
        for i, frame in enumerate(dense_frames):
            frame_path = shot_dir / f"frame_{i:05d}.png"
            self._tensor_to_pil(frame).save(frame_path)
            if progress_callback:
                progress_callback(i + 1, len(dense_frames))

        elapsed = time.perf_counter() - t0
        logger.info(
            "Shot %s interpolated: %d frames in %.1fs (%.1f fps throughput)",
            keyframe_set.shot_id,
            len(dense_frames),
            elapsed,
            len(dense_frames) / max(elapsed, 0.001),
        )

        return InterpolationResult(
            shot_id=keyframe_set.shot_id,
            frame_dir=str(shot_dir),
            frame_count=len(dense_frames),
            fps=self.target_fps,
        )

    def _recursive_interpolate(
        self, frames: list[torch.Tensor]
    ) -> list[torch.Tensor]:
        """Recursively interpolate between frame pairs.

        Each pass inserts one intermediate frame between every
        consecutive pair, doubling the frame count.

        Pass 0: [A, B, C] (3 frames)
        Pass 1: [A, ab, B, bc, C] (5 frames)
        Pass 2: [A, a_ab, ab, ab_B, B, B_bc, bc, bc_C, C] (9 frames)
        """
        current = frames

        for pass_idx in range(self.recursive_passes):
            interpolated = [current[0]]

            for i in range(len(current) - 1):
                mid = self.rife.interpolate_pair(
                    current[i], current[i + 1], timestep=0.5
                )
                interpolated.append(mid)
                interpolated.append(current[i + 1])

            current = interpolated
            logger.debug(
                "Interpolation pass %d: %d frames", pass_idx + 1, len(current)
            )

        return current

    def _resample_frames(
        self, frames: list[torch.Tensor], target_count: int
    ) -> list[torch.Tensor]:
        """Resample frame sequence to exact target count.

        Uses nearest-neighbor indexing to select frames from the
        interpolated sequence. This preserves the temporal distribution
        without introducing additional interpolation artifacts.
        """
        if len(frames) == target_count:
            return frames

        indices = np.linspace(0, len(frames) - 1, target_count, dtype=int)
        return [frames[i] for i in indices]

    def _load_keyframes(self, keyframe_set: KeyframeSet) -> list[torch.Tensor]:
        """Load keyframe images and convert to normalized tensors."""
        tensors = []
        for path in keyframe_set.frames:
            img = Image.open(path).convert("RGB")
            arr = np.array(img).astype(np.float32) / 255.0
            tensor = (
                torch.from_numpy(arr)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(self.device)
            )
            tensors.append(tensor)
        return tensors

    @staticmethod
    def _tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
        """Convert a [1, 3, H, W] tensor to PIL Image."""
        arr = (
            tensor.squeeze(0)
            .clamp(0, 1)
            .mul(255)
            .byte()
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        return Image.fromarray(arr)
