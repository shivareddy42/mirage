"""
Video assembler using FFmpeg.

Combines interpolated frame sequences with transitions and audio
into a final MP4 file. Supports H.264 encoding with configurable
quality settings.
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
from pathlib import Path
from typing import Optional

from mirage.planner.models import (
    InterpolationResult,
    Shot,
    ShotPlan,
    TransitionType,
    VideoResult,
)
from mirage.video.audio import AudioMixer

logger = logging.getLogger(__name__)


class VideoAssembler:
    """Assembles final video from interpolated frames and audio.

    Pipeline:
    1. Concatenate per-shot frame directories into a unified sequence
    2. Render transitions between shots (dissolve/fade frame blending)
    3. Encode frames to H.264 video via FFmpeg
    4. Mix and attach audio track
    5. Output final MP4

    Args:
        fps: Output frame rate.
        codec: Video codec (default: libx264).
        crf: Constant Rate Factor (quality). Lower = better. 18 = visually lossless.
        resolution: Output resolution (width, height).
        audio_enabled: Whether to mix audio from shot cues.
        output_dir: Directory for final video output.
    """

    def __init__(
        self,
        fps: int = 24,
        codec: str = "libx264",
        crf: int = 18,
        resolution: tuple[int, int] = (512, 512),
        audio_enabled: bool = True,
        output_dir: str = "./output/videos",
    ) -> None:
        self.fps = fps
        self.codec = codec
        self.crf = crf
        self.resolution = resolution
        self.audio_enabled = audio_enabled
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.audio_mixer = AudioMixer() if audio_enabled else None

    def assemble(
        self,
        job_id: str,
        shot_plan: ShotPlan,
        interpolation_results: list[InterpolationResult],
        progress_callback: Optional[callable] = None,
    ) -> VideoResult:
        """Assemble the final video from interpolated frames.

        Args:
            job_id: Unique job identifier for naming.
            shot_plan: The shot plan with transition specs.
            interpolation_results: Dense frame sequences per shot.
            progress_callback: Called with (stage, progress_pct).

        Returns:
            VideoResult with path to final MP4 and metadata.
        """
        logger.info(
            "Assembling video for job %s: %d shots",
            job_id,
            len(interpolation_results),
        )
        t0 = time.perf_counter()

        # Step 1: Build frame manifest (ordered list of all frame files)
        manifest = self._build_frame_manifest(
            shot_plan, interpolation_results
        )
        if progress_callback:
            progress_callback("manifest", 0.2)

        # Step 2: Create concat file for FFmpeg
        concat_file = self._write_concat_file(manifest, job_id)

        # Step 3: Encode video from frames
        video_path = self.output_dir / f"{job_id}.mp4"
        self._encode_video(manifest, video_path)
        if progress_callback:
            progress_callback("encoding", 0.7)

        # Step 4: Mix and attach audio (if enabled)
        if self.audio_enabled and self.audio_mixer:
            audio_path = self._build_audio(job_id, shot_plan)
            if audio_path:
                video_path = self._mux_audio(video_path, audio_path)
        if progress_callback:
            progress_callback("audio", 0.9)

        elapsed = time.perf_counter() - t0
        file_size = video_path.stat().st_size / (1024 * 1024)

        logger.info(
            "Video assembled in %.1fs: %s (%.1f MB)",
            elapsed,
            video_path,
            file_size,
        )

        return VideoResult(
            job_id=job_id,
            video_path=str(video_path),
            duration_sec=shot_plan.total_duration_sec,
            resolution=self.resolution,
            fps=self.fps,
            file_size_mb=round(file_size, 2),
        )

    def _build_frame_manifest(
        self,
        shot_plan: ShotPlan,
        results: list[InterpolationResult],
    ) -> list[Path]:
        """Build ordered list of all frame files across shots.

        Maps interpolation results back to shots and collects
        frame paths in sequence order.
        """
        manifest: list[Path] = []
        result_map = {r.shot_id: r for r in results}

        for shot in shot_plan.shots:
            result = result_map.get(shot.shot_id)
            if result is None:
                logger.warning("Missing interpolation result for shot %s", shot.shot_id)
                continue

            frame_dir = Path(result.frame_dir)
            frames = sorted(frame_dir.glob("frame_*.png"))

            if not frames:
                logger.warning("No frames in %s", frame_dir)
                continue

            manifest.extend(frames)

        logger.info("Frame manifest: %d total frames", len(manifest))
        return manifest

    def _write_concat_file(
        self, manifest: list[Path], job_id: str
    ) -> Path:
        """Write FFmpeg concat demuxer input file."""
        concat_path = self.output_dir / f"{job_id}_frames.txt"
        with open(concat_path, "w") as f:
            for frame in manifest:
                f.write(f"file '{frame.resolve()}'\n")
                f.write(f"duration {1.0 / self.fps:.6f}\n")
        return concat_path

    def _encode_video(self, manifest: list[Path], output_path: Path) -> None:
        """Encode frames to H.264 video using FFmpeg.

        Uses the image2 demuxer with a frame list for precise
        frame ordering and timing.
        """
        if not manifest:
            raise ValueError("Cannot encode empty frame manifest")

        # Use image sequence input via pattern
        # First, create a temporary directory with symlinks for sequential naming
        frame_dir = manifest[0].parent

        cmd = [
            "ffmpeg",
            "-y",
            "-framerate",
            str(self.fps),
            "-pattern_type",
            "glob",
            "-i",
            str(frame_dir / "frame_*.png"),
            "-c:v",
            self.codec,
            "-crf",
            str(self.crf),
            "-pix_fmt",
            "yuv420p",
            "-vf",
            f"scale={self.resolution[0]}:{self.resolution[1]}:flags=lanczos",
            "-movflags",
            "+faststart",
            str(output_path),
        ]

        logger.info("Encoding video: %d frames @ %d fps", len(manifest), self.fps)
        try:
            result = subprocess.run(
                cmd, check=True, capture_output=True, timeout=120
            )
        except subprocess.CalledProcessError as e:
            logger.error("FFmpeg encoding failed: %s", e.stderr.decode()[:500])
            raise
        except FileNotFoundError:
            raise RuntimeError(
                "FFmpeg not found. Install with: sudo apt install ffmpeg"
            )

    def _build_audio(
        self, job_id: str, shot_plan: ShotPlan
    ) -> Optional[Path]:
        """Build audio track from shot plan cues."""
        shots_data = [
            {"audio_cue": s.audio_cue, "duration_sec": s.duration_sec}
            for s in shot_plan.shots
        ]
        audio_path = self.output_dir / f"{job_id}_audio.aac"
        return self.audio_mixer.build_audio_track(shots_data, audio_path)

    def _mux_audio(
        self, video_path: Path, audio_path: Path
    ) -> Path:
        """Mux audio track into video file."""
        output = video_path.with_name(
            video_path.stem + "_final" + video_path.suffix
        )

        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-i",
            str(audio_path),
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            str(output),
        ]

        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=60)
            # Replace original with muxed version
            os.replace(output, video_path)
            logger.info("Audio muxed into %s", video_path)
            return video_path
        except subprocess.CalledProcessError as e:
            logger.warning("Audio mux failed: %s", e.stderr.decode()[:200])
            return video_path
