"""Tests for frame interpolation and temporal smoothing."""

from __future__ import annotations

import torch
import pytest

from mirage.interpolation.temporal import TemporalSmoother


class TestTemporalSmoother:
    def test_kernel_odd_required(self) -> None:
        with pytest.raises(ValueError, match="odd"):
            TemporalSmoother(kernel_size=4)

    def test_kernel_shape(self) -> None:
        smoother = TemporalSmoother(kernel_size=5, sigma=1.0)
        assert smoother.kernel.shape == (5,)
        assert abs(smoother.kernel.sum().item() - 1.0) < 1e-5

    def test_short_sequence_passthrough(self) -> None:
        smoother = TemporalSmoother(kernel_size=5)
        frames = [torch.rand(1, 3, 8, 8) for _ in range(3)]
        result = smoother.smooth(frames)
        assert len(result) == 3  # Too short, returned as-is

    def test_smooth_preserves_shape(self) -> None:
        smoother = TemporalSmoother(kernel_size=3, sigma=0.5)
        frames = [torch.rand(1, 3, 16, 16) for _ in range(10)]
        result = smoother.smooth(frames)

        assert len(result) == 10
        for f in result:
            assert f.shape == (1, 3, 16, 16)

    def test_smooth_output_range(self) -> None:
        smoother = TemporalSmoother(kernel_size=3, sigma=1.0)
        frames = [torch.rand(1, 3, 8, 8) for _ in range(8)]
        result = smoother.smooth(frames)

        for f in result:
            assert f.min() >= 0.0
            assert f.max() <= 1.0

    def test_constant_sequence_unchanged(self) -> None:
        smoother = TemporalSmoother(kernel_size=3, sigma=1.0)
        constant = torch.full((1, 3, 8, 8), 0.5)
        frames = [constant.clone() for _ in range(10)]
        result = smoother.smooth(frames)

        for f in result:
            assert torch.allclose(f, constant, atol=1e-5)

    def test_reduces_temporal_variance(self) -> None:
        smoother = TemporalSmoother(kernel_size=5, sigma=1.5)

        # Create sequence with high-frequency temporal noise
        base = torch.full((1, 3, 8, 8), 0.5)
        frames = []
        for i in range(20):
            noise = torch.randn(1, 3, 8, 8) * 0.1
            frames.append((base + noise).clamp(0, 1))

        result = smoother.smooth(frames)

        # Measure temporal variance (pixel-wise std across time)
        original_stack = torch.cat(frames, dim=0)
        smoothed_stack = torch.cat(result, dim=0)

        original_var = original_stack.var(dim=0).mean().item()
        smoothed_var = smoothed_stack.var(dim=0).mean().item()

        assert smoothed_var < original_var, (
            f"Smoothing should reduce variance: {smoothed_var:.6f} >= {original_var:.6f}"
        )
