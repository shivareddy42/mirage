"""
Video transition rendering between shots.

Generates intermediate frames for dissolves, fades, and wipes
that connect shots in the final video assembly.
"""

from __future__ import annotations

import logging

import numpy as np
import torch

from mirage.planner.models import TransitionType

logger = logging.getLogger(__name__)


class TransitionRenderer:
    """Renders video transitions between consecutive shots.

    Supports cut (no-op), dissolve (alpha crossfade), fade-to-black,
    fade-to-white, and wipe transitions.

    Args:
        fps: Output frame rate (determines transition frame count).
        default_duration_sec: Default transition duration in seconds.
    """

    def __init__(
        self,
        fps: int = 24,
        default_duration_sec: float = 0.5,
    ) -> None:
        self.fps = fps
        self.default_duration_sec = default_duration_sec

    def render(
        self,
        outgoing_frames: list[torch.Tensor],
        incoming_frames: list[torch.Tensor],
        transition_type: TransitionType,
        duration_sec: float | None = None,
    ) -> list[torch.Tensor]:
        """Render transition frames between two shots.

        Takes the tail of the outgoing shot and head of the incoming
        shot, then blends them according to the transition type.

        Args:
            outgoing_frames: Last N frames of the outgoing shot.
            incoming_frames: First N frames of the incoming shot.
            transition_type: Type of transition to render.
            duration_sec: Override transition duration.

        Returns:
            List of transition frames (replaces overlap region).
        """
        duration = duration_sec or self.default_duration_sec
        num_frames = max(1, int(duration * self.fps))

        if transition_type == TransitionType.CUT:
            return self._render_cut()
        elif transition_type == TransitionType.DISSOLVE:
            return self._render_dissolve(
                outgoing_frames, incoming_frames, num_frames
            )
        elif transition_type == TransitionType.FADE_BLACK:
            return self._render_fade(
                outgoing_frames, incoming_frames, num_frames, fade_color=0.0
            )
        elif transition_type == TransitionType.FADE_WHITE:
            return self._render_fade(
                outgoing_frames, incoming_frames, num_frames, fade_color=1.0
            )
        elif transition_type == TransitionType.WIPE:
            return self._render_wipe(
                outgoing_frames, incoming_frames, num_frames
            )
        else:
            logger.warning("Unknown transition type: %s", transition_type)
            return self._render_cut()

    def _render_cut(self) -> list[torch.Tensor]:
        """Hard cut — no transition frames needed."""
        return []

    def _render_dissolve(
        self,
        outgoing: list[torch.Tensor],
        incoming: list[torch.Tensor],
        num_frames: int,
    ) -> list[torch.Tensor]:
        """Alpha-blended crossfade between shots.

        Linearly interpolates alpha from 1.0 (outgoing) to 0.0
        over the transition duration.
        """
        frames = []
        for i in range(num_frames):
            alpha = i / max(num_frames - 1, 1)

            # Use last available frame if we run out
            out_idx = min(i, len(outgoing) - 1)
            in_idx = min(i, len(incoming) - 1)

            blended = outgoing[out_idx] * (1.0 - alpha) + incoming[in_idx] * alpha
            frames.append(blended.clamp(0, 1))

        return frames

    def _render_fade(
        self,
        outgoing: list[torch.Tensor],
        incoming: list[torch.Tensor],
        num_frames: int,
        fade_color: float = 0.0,
    ) -> list[torch.Tensor]:
        """Fade through a solid color (black or white).

        First half: outgoing fades to color.
        Second half: color fades to incoming.
        """
        frames = []
        half = num_frames // 2

        # Fade out
        for i in range(half):
            alpha = i / max(half - 1, 1)
            out_idx = min(i, len(outgoing) - 1)
            blended = outgoing[out_idx] * (1.0 - alpha) + fade_color * alpha
            frames.append(blended.clamp(0, 1))

        # Fade in
        for i in range(num_frames - half):
            alpha = i / max(num_frames - half - 1, 1)
            in_idx = min(i, len(incoming) - 1)
            blended = fade_color * (1.0 - alpha) + incoming[in_idx] * alpha
            frames.append(blended.clamp(0, 1))

        return frames

    def _render_wipe(
        self,
        outgoing: list[torch.Tensor],
        incoming: list[torch.Tensor],
        num_frames: int,
    ) -> list[torch.Tensor]:
        """Left-to-right wipe transition.

        A vertical edge sweeps across the frame, revealing the
        incoming shot behind the outgoing shot.
        """
        frames = []

        for i in range(num_frames):
            progress = i / max(num_frames - 1, 1)

            out_idx = min(i, len(outgoing) - 1)
            in_idx = min(i, len(incoming) - 1)

            out_frame = outgoing[out_idx]
            in_frame = incoming[in_idx]

            _, _, H, W = out_frame.shape
            split_x = int(progress * W)

            composite = out_frame.clone()
            if split_x > 0:
                composite[:, :, :, :split_x] = in_frame[:, :, :, :split_x]

            frames.append(composite)

        return frames

    def get_overlap_frames(self, duration_sec: float | None = None) -> int:
        """Calculate number of overlapping frames needed for transition."""
        duration = duration_sec or self.default_duration_sec
        return max(1, int(duration * self.fps))
