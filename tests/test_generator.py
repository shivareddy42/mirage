"""Tests for the diffusion module — optimizer and presets."""

from __future__ import annotations

import pytest

from mirage.diffusion.optimizer import CUDAStreamPool, InferenceOptimizer, OptimizationStats
from mirage.diffusion.presets import NEGATIVE_PROMPTS, STYLE_PRESETS, build_prompt


class TestBuildPrompt:
    def test_basic_prompt(self) -> None:
        pos, neg = build_prompt("A sunset over mountains")
        assert "sunset over mountains" in pos
        assert "blurry" in neg  # default negative

    def test_with_global_style(self) -> None:
        pos, neg = build_prompt(
            "A sunset over mountains",
            global_style="cinematic, golden hour",
        )
        assert "cinematic" in pos
        assert "sunset" in pos

    def test_with_style_preset(self) -> None:
        pos, neg = build_prompt(
            "A sunset over mountains",
            style_preset="anime",
        )
        assert "anime" in pos.lower() or "ghibli" in pos.lower()
        assert "photorealistic" in neg  # anime negative prompt

    def test_with_style_modifiers(self) -> None:
        pos, neg = build_prompt(
            "A sunset over mountains",
            style_modifiers=["bokeh", "lens flare"],
        )
        assert "bokeh" in pos
        assert "lens flare" in pos

    def test_unknown_preset_uses_default_negative(self) -> None:
        pos, neg = build_prompt(
            "A sunset over mountains",
            style_preset="nonexistent_preset",
        )
        assert neg == NEGATIVE_PROMPTS["default"]

    def test_all_presets_have_required_keys(self) -> None:
        for name, preset in STYLE_PRESETS.items():
            assert "prompt_prefix" in preset, f"Missing prompt_prefix in {name}"
            assert "negative_key" in preset, f"Missing negative_key in {name}"
            assert preset["negative_key"] in NEGATIVE_PROMPTS, (
                f"Invalid negative_key in {name}"
            )


class TestOptimizationStats:
    def test_avg_batch_time_zero_batches(self) -> None:
        stats = OptimizationStats()
        assert stats.avg_batch_time_sec == 0.0

    def test_avg_batch_time_computed(self) -> None:
        stats = OptimizationStats(
            total_inference_time_sec=10.0, batches_processed=5
        )
        assert stats.avg_batch_time_sec == 2.0


class TestInferenceOptimizer:
    def test_default_config(self) -> None:
        opt = InferenceOptimizer()
        assert opt.fp16 is True
        assert opt.compile_unet is True
        assert opt.use_xformers is True

    def test_cpu_dtype(self) -> None:
        opt = InferenceOptimizer(fp16=False)
        import torch
        assert opt.get_dtype() == torch.float32

    def test_stats_initialized(self) -> None:
        opt = InferenceOptimizer()
        assert opt.stats.fp16_enabled is False
        assert opt.stats.batches_processed == 0
