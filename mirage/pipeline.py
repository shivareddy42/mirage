"""
Main pipeline orchestrator for Mirage.

Chains the scene planner, keyframe generator, frame interpolator,
and video assembler into a single end-to-end generation pipeline
with progress tracking and error recovery.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

from mirage.diffusion.generator import KeyframeGenerator
from mirage.interpolation.interpolator import FrameInterpolator
from mirage.interpolation.temporal import TemporalSmoother
from mirage.planner.models import (
    GenerationJob,
    JobStatus,
    PipelineConfig,
    VideoResult,
)
from mirage.planner.scene_planner import ScenePlanner
from mirage.utils.config import load_config
from mirage.utils.device import get_device
from mirage.utils.logging import setup_logging
from mirage.video.assembler import VideoAssembler

logger = logging.getLogger(__name__)


class MiragePipeline:
    """End-to-end video generation pipeline.

    Orchestrates all pipeline stages and manages state transitions
    for generation jobs. Designed for both synchronous (CLI) and
    asynchronous (API worker) execution.

    Usage:
        pipeline = MiragePipeline.from_config("configs/default.yaml")
        result = pipeline.generate("A samurai in a cherry blossom forest")

    Args:
        config: Pipeline configuration.
    """

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config

        # Initialize components (lazy-loaded on first use)
        self._planner: Optional[ScenePlanner] = None
        self._generator: Optional[KeyframeGenerator] = None
        self._interpolator: Optional[FrameInterpolator] = None
        self._smoother: Optional[TemporalSmoother] = None
        self._assembler: Optional[VideoAssembler] = None

    @classmethod
    def from_config(
        cls, config_path: str | Path | None = None, **overrides
    ) -> MiragePipeline:
        """Create pipeline from YAML config file.

        Args:
            config_path: Path to config YAML. Uses default if None.
            **overrides: Key-value overrides applied after config load.

        Returns:
            Configured MiragePipeline instance.
        """
        config = load_config(config_path, overrides=overrides or None)
        return cls(config)

    @property
    def planner(self) -> ScenePlanner:
        if self._planner is None:
            self._planner = ScenePlanner(
                model=self.config.planner_model,
                api_base=self.config.planner_api_base,
                max_retries=self.config.planner_max_retries,
                max_shots=self.config.max_shots,
            )
        return self._planner

    @property
    def generator(self) -> KeyframeGenerator:
        if self._generator is None:
            self._generator = KeyframeGenerator(
                model_id=self.config.diffusion_model_id,
                batch_size=self.config.batch_size,
                num_inference_steps=self.config.num_inference_steps,
                guidance_scale=self.config.guidance_scale,
                optimizer_config={
                    "fp16": self.config.fp16,
                    "compile_unet": self.config.compile_unet,
                    "use_xformers": self.config.use_xformers,
                },
            )
        return self._generator

    @property
    def interpolator(self) -> FrameInterpolator:
        if self._interpolator is None:
            self._interpolator = FrameInterpolator(
                target_fps=self.config.target_fps,
                recursive_passes=self.config.recursive_passes,
            )
        return self._interpolator

    @property
    def smoother(self) -> TemporalSmoother:
        if self._smoother is None:
            device = str(get_device())
            self._smoother = TemporalSmoother(device=device)
        return self._smoother

    @property
    def assembler(self) -> VideoAssembler:
        if self._assembler is None:
            self._assembler = VideoAssembler(
                fps=self.config.target_fps,
                codec=self.config.codec,
                crf=self.config.crf,
                resolution=self.config.resolution,
                audio_enabled=self.config.audio_enabled,
            )
        return self._assembler

    def generate(
        self,
        prompt: str,
        target_duration_sec: float = 10.0,
        style_preset: Optional[str] = None,
        progress_callback: Optional[callable] = None,
    ) -> VideoResult:
        """Run the full generation pipeline.

        Stages:
        1. Scene Planning — LLM decomposes prompt into shot sequence
        2. Keyframe Generation — SD generates keyframes per shot
        3. Frame Interpolation — RIFE fills frames for temporal coherence
        4. Temporal Smoothing — Gaussian filter reduces flicker
        5. Video Assembly — FFmpeg encodes final MP4 with audio

        Args:
            prompt: Natural language scene description.
            target_duration_sec: Target video duration.
            style_preset: Optional style preset name.
            progress_callback: Called with (stage: str, progress: float).

        Returns:
            VideoResult with path to generated video and metadata.
        """
        job = GenerationJob(prompt=prompt)
        logger.info("Starting generation job %s: '%s'", job.job_id, prompt[:80])
        t_start = time.perf_counter()

        try:
            # Stage 1: Scene Planning
            self._update_job(job, JobStatus.PLANNING, 0.0, "Decomposing scene")
            if progress_callback:
                progress_callback("planning", 0.0)

            shot_plan = self.planner.plan(
                prompt=prompt,
                target_duration_sec=target_duration_sec,
            )
            job.shot_plan = shot_plan
            logger.info(
                "Shot plan: %d shots, %.1fs total, style='%s'",
                shot_plan.num_shots,
                shot_plan.total_duration_sec,
                shot_plan.global_style[:50],
            )

            # Stage 2: Keyframe Generation
            self._update_job(job, JobStatus.GENERATING, 0.15, "Generating keyframes")
            if progress_callback:
                progress_callback("generating", 0.15)

            keyframe_sets = self.generator.generate_keyframes(
                shot_plan=shot_plan,
                style_preset=style_preset,
                progress_callback=lambda cur, tot: (
                    progress_callback(
                        "generating", 0.15 + 0.45 * (cur / max(tot, 1))
                    )
                    if progress_callback
                    else None
                ),
            )
            job.keyframe_sets = keyframe_sets

            # Stage 3: Frame Interpolation
            self._update_job(
                job, JobStatus.INTERPOLATING, 0.60, "Interpolating frames"
            )
            if progress_callback:
                progress_callback("interpolating", 0.60)

            interpolation_results = []
            for i, (shot, kf_set) in enumerate(
                zip(shot_plan.shots, keyframe_sets)
            ):
                result = self.interpolator.interpolate_shot(
                    keyframe_set=kf_set,
                    shot_duration_sec=shot.duration_sec,
                )

                # Apply temporal smoothing if enabled
                if self.config.temporal_smooth:
                    self.smoother.smooth_from_directory(result.frame_dir)

                interpolation_results.append(result)

                if progress_callback:
                    shot_progress = (i + 1) / shot_plan.num_shots
                    progress_callback(
                        "interpolating", 0.60 + 0.20 * shot_progress
                    )

            job.interpolation_results = interpolation_results

            # Stage 4: Video Assembly
            self._update_job(job, JobStatus.ASSEMBLING, 0.80, "Assembling video")
            if progress_callback:
                progress_callback("assembling", 0.80)

            video_result = self.assembler.assemble(
                job_id=job.job_id,
                shot_plan=shot_plan,
                interpolation_results=interpolation_results,
            )

            # Complete
            self._update_job(job, JobStatus.COMPLETE, 1.0, "Done")
            job.result = video_result

            elapsed = time.perf_counter() - t_start
            logger.info(
                "Job %s complete in %.1fs — %s (%.1f MB)",
                job.job_id,
                elapsed,
                video_result.video_path,
                video_result.file_size_mb,
            )

            if progress_callback:
                progress_callback("complete", 1.0)

            return video_result

        except Exception as e:
            self._update_job(job, JobStatus.FAILED, job.progress, str(e))
            logger.error("Job %s failed: %s", job.job_id, e, exc_info=True)
            raise

    @staticmethod
    def _update_job(
        job: GenerationJob,
        status: JobStatus,
        progress: float,
        stage: str,
    ) -> None:
        """Update job state."""
        job.status = status
        job.progress = progress
        job.current_stage = stage


def main() -> None:
    """CLI entry point for running the pipeline."""
    import argparse

    parser = argparse.ArgumentParser(description="Mirage Video Generation Pipeline")
    parser.add_argument("prompt", help="Text prompt for video generation")
    parser.add_argument(
        "--config", "-c", default=None, help="Path to config YAML"
    )
    parser.add_argument(
        "--duration", "-d", type=float, default=10.0, help="Target duration (seconds)"
    )
    parser.add_argument(
        "--style", "-s", default=None, help="Style preset name"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="Enable debug logging"
    )
    args = parser.parse_args()

    setup_logging(level="DEBUG" if args.verbose else "INFO")

    pipeline = MiragePipeline.from_config(args.config)
    result = pipeline.generate(
        prompt=args.prompt,
        target_duration_sec=args.duration,
        style_preset=args.style,
        progress_callback=lambda stage, p: print(
            f"\r[{stage}] {p*100:.0f}%", end="", flush=True
        ),
    )

    print(f"\nVideo saved: {result.video_path}")


if __name__ == "__main__":
    main()
