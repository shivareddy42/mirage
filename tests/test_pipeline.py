"""Integration tests for the full Mirage pipeline."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from mirage.planner.models import (
    GenerationJob,
    JobStatus,
    PipelineConfig,
    ShotPlan,
    VideoResult,
)
from mirage.pipeline import MiragePipeline


class TestPipelineConfig:
    def test_default_config_loads(self) -> None:
        config = PipelineConfig()
        assert config.batch_size == 4
        assert config.target_fps == 24
        assert config.fp16 is True

    def test_config_override(self) -> None:
        config = PipelineConfig(batch_size=8, target_fps=30)
        assert config.batch_size == 8
        assert config.target_fps == 30

    def test_resolution_tuple(self) -> None:
        config = PipelineConfig(resolution=(1024, 1024))
        assert config.resolution == (1024, 1024)

    def test_all_defaults_are_valid(self) -> None:
        config = PipelineConfig()
        assert config.planner_model == "gpt-4"
        assert config.diffusion_model_id == "stabilityai/stable-diffusion-2-1"
        assert config.interpolation_model == "rife-v4.6"
        assert config.codec == "libx264"
        assert config.crf == 18
        assert config.max_shots == 6
        assert config.max_workers == 2


class TestMiragePipeline:
    def test_pipeline_init(self) -> None:
        config = PipelineConfig()
        pipeline = MiragePipeline(config)
        assert pipeline.config.batch_size == 4

    def test_lazy_component_loading(self) -> None:
        config = PipelineConfig()
        pipeline = MiragePipeline(config)
        assert pipeline._planner is None
        assert pipeline._generator is None
        assert pipeline._interpolator is None
        assert pipeline._smoother is None
        assert pipeline._assembler is None

    def test_planner_property_creates_instance(self) -> None:
        config = PipelineConfig()
        pipeline = MiragePipeline(config)
        planner = pipeline.planner
        assert planner is not None
        assert pipeline._planner is planner

    def test_planner_property_returns_same_instance(self) -> None:
        config = PipelineConfig()
        pipeline = MiragePipeline(config)
        p1 = pipeline.planner
        p2 = pipeline.planner
        assert p1 is p2

    def test_interpolator_respects_config(self) -> None:
        config = PipelineConfig(target_fps=30, recursive_passes=4)
        pipeline = MiragePipeline(config)
        interp = pipeline.interpolator
        assert interp.target_fps == 30
        assert interp.recursive_passes == 4

    def test_assembler_respects_config(self) -> None:
        config = PipelineConfig(
            target_fps=30, codec="libx265", crf=22, resolution=(1024, 1024)
        )
        pipeline = MiragePipeline(config)
        assembler = pipeline.assembler
        assert assembler.fps == 30
        assert assembler.codec == "libx265"
        assert assembler.crf == 22
        assert assembler.resolution == (1024, 1024)

    def test_update_job_status(self) -> None:
        job = GenerationJob(prompt="test")
        MiragePipeline._update_job(job, JobStatus.GENERATING, 0.5, "Generating keyframes")
        assert job.status == JobStatus.GENERATING
        assert job.progress == 0.5
        assert job.current_stage == "Generating keyframes"

    @pytest.mark.slow
    def test_from_config_default(self) -> None:
        pipeline = MiragePipeline.from_config()
        assert pipeline.config.diffusion_model_id == "stabilityai/stable-diffusion-2-1"


class TestGenerationJob:
    def test_job_defaults(self) -> None:
        job = GenerationJob(prompt="test prompt")
        assert job.status == JobStatus.QUEUED
        assert job.progress == 0.0
        assert job.error is None
        assert job.result is None
        assert len(job.job_id) == 16

    def test_job_status_transitions(self) -> None:
        job = GenerationJob(prompt="test")
        for status in [
            JobStatus.PLANNING,
            JobStatus.GENERATING,
            JobStatus.INTERPOLATING,
            JobStatus.ASSEMBLING,
            JobStatus.COMPLETE,
        ]:
            job.status = status
            assert job.status == status

    def test_job_with_error(self) -> None:
        job = GenerationJob(prompt="test")
        job.status = JobStatus.FAILED
        job.error = "Out of GPU memory"
        assert job.error == "Out of GPU memory"
