"""Tests for video transition rendering."""

from __future__ import annotations

import torch
import pytest

from mirage.planner.models import TransitionType
from mirage.video.transitions import TransitionRenderer


@pytest.fixture
def renderer() -> TransitionRenderer:
    return TransitionRenderer(fps=24, default_duration_sec=0.5)


@pytest.fixture
def frame_pair() -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    black = [torch.zeros(1, 3, 16, 16) for _ in range(12)]
    white = [torch.ones(1, 3, 16, 16) for _ in range(12)]
    return black, white


class TestTransitionRenderer:
    def test_cut_returns_empty(
        self, renderer: TransitionRenderer, frame_pair
    ) -> None:
        out, inc = frame_pair
        result = renderer.render(out, inc, TransitionType.CUT)
        assert result == []

    def test_dissolve_frame_count(
        self, renderer: TransitionRenderer, frame_pair
    ) -> None:
        out, inc = frame_pair
        result = renderer.render(out, inc, TransitionType.DISSOLVE)
        expected_frames = int(0.5 * 24)
        assert len(result) == expected_frames

    def test_dissolve_blends_correctly(
        self, renderer: TransitionRenderer, frame_pair
    ) -> None:
        out, inc = frame_pair
        result = renderer.render(out, inc, TransitionType.DISSOLVE)

        # First frame should be close to black (outgoing)
        assert result[0].mean().item() < 0.15

        # Last frame should be close to white (incoming)
        assert result[-1].mean().item() > 0.85

    def test_fade_black_passes_through_black(
        self, renderer: TransitionRenderer, frame_pair
    ) -> None:
        out, inc = frame_pair
        result = renderer.render(out, inc, TransitionType.FADE_BLACK)
        assert len(result) > 0

        # Middle frame should be near black
        mid = len(result) // 2
        assert result[mid].mean().item() < 0.2

    def test_fade_white_passes_through_white(
        self, renderer: TransitionRenderer, frame_pair
    ) -> None:
        out, inc = frame_pair
        result = renderer.render(out, inc, TransitionType.FADE_WHITE)
        mid = len(result) // 2
        assert result[mid].mean().item() > 0.8

    def test_wipe_progressive_reveal(
        self, renderer: TransitionRenderer, frame_pair
    ) -> None:
        out, inc = frame_pair
        result = renderer.render(out, inc, TransitionType.WIPE)
        assert len(result) > 0

        # Each successive frame should have more white (incoming)
        means = [f.mean().item() for f in result]
        for i in range(1, len(means)):
            assert means[i] >= means[i - 1] - 0.01

    def test_custom_duration(
        self, renderer: TransitionRenderer, frame_pair
    ) -> None:
        out, inc = frame_pair
        result = renderer.render(
            out, inc, TransitionType.DISSOLVE, duration_sec=1.0
        )
        assert len(result) == 24  # 1.0s * 24fps

    def test_overlap_frames_calculation(self, renderer: TransitionRenderer) -> None:
        assert renderer.get_overlap_frames() == 12  # 0.5s * 24fps
        assert renderer.get_overlap_frames(1.0) == 24
