"""
Core data models for the Mirage pipeline.

All inter-module communication uses these Pydantic schemas
for validation and serialization.
"""

from __future__ import annotations

import uuid
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


class CameraAngle(str, Enum):
    WIDE = "wide"
    MEDIUM = "medium"
    CLOSE_UP = "close_up"
    EXTREME_CLOSE_UP = "extreme_close_up"
    OVERHEAD = "overhead"
    LOW_ANGLE = "low_angle"
    TRACKING = "tracking"
    STATIC = "static"


class CameraMovement(str, Enum):
    STATIC = "static"
    PAN_LEFT = "pan_left"
    PAN_RIGHT = "pan_right"
    TILT_UP = "tilt_up"
    TILT_DOWN = "tilt_down"
    DOLLY_IN = "dolly_in"
    DOLLY_OUT = "dolly_out"
    TRACKING = "tracking"
    CRANE_UP = "crane_up"
    CRANE_DOWN = "crane_down"


class TransitionType(str, Enum):
    CUT = "cut"
    DISSOLVE = "dissolve"
    FADE_BLACK = "fade_black"
    FADE_WHITE = "fade_white"
    WIPE = "wipe"


class JobStatus(str, Enum):
    QUEUED = "queued"
    PLANNING = "planning"
    GENERATING = "generating"
    INTERPOLATING = "interpolating"
    ASSEMBLING = "assembling"
    COMPLETE = "complete"
    FAILED = "failed"


class Shot(BaseModel):
    """Single shot in a video sequence."""

    shot_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    description: str = Field(
        ...,
        min_length=10,
        max_length=500,
        description="Visual prompt for Stable Diffusion keyframe generation",
    )
    camera_angle: CameraAngle = CameraAngle.MEDIUM
    camera_movement: CameraMovement = CameraMovement.STATIC
    duration_sec: float = Field(
        default=3.0, ge=1.0, le=10.0, description="Shot duration in seconds"
    )
    transition: TransitionType = TransitionType.CUT
    audio_cue: Optional[str] = Field(
        default=None, description="Ambient sound tag (e.g., 'wind', 'footsteps')"
    )
    style_modifiers: list[str] = Field(
        default_factory=list,
        description="Additional SD prompt tokens (lighting, color grade)",
    )
    seed: Optional[int] = Field(
        default=None, description="Deterministic seed for reproducibility"
    )

    @field_validator("style_modifiers")
    @classmethod
    def limit_style_modifiers(cls, v: list[str]) -> list[str]:
        if len(v) > 10:
            raise ValueError("Maximum 10 style modifiers per shot")
        return v


class ShotPlan(BaseModel):
    """Complete shot plan produced by the scene planner."""

    plan_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    original_prompt: str
    shots: list[Shot] = Field(..., min_length=1, max_length=12)
    global_style: str = Field(
        default="",
        description="Style prefix applied to all shots for visual consistency",
    )
    total_duration_sec: float = Field(default=0.0)

    def model_post_init(self, __context) -> None:
        self.total_duration_sec = sum(s.duration_sec for s in self.shots)

    @property
    def num_shots(self) -> int:
        return len(self.shots)


class KeyframeSet(BaseModel):
    """Keyframes generated for a single shot."""

    shot_id: str
    frames: list[str] = Field(
        ..., description="File paths to keyframe images (PNG)"
    )
    width: int = 512
    height: int = 512
    seed_used: int = 0


class InterpolationResult(BaseModel):
    """Dense frame sequence after interpolation."""

    shot_id: str
    frame_dir: str = Field(description="Directory containing interpolated frames")
    frame_count: int
    fps: int = 24


class VideoResult(BaseModel):
    """Final assembled video output."""

    job_id: str
    video_path: str
    duration_sec: float
    resolution: tuple[int, int] = (512, 512)
    fps: int = 24
    file_size_mb: float = 0.0


class GenerationJob(BaseModel):
    """Top-level job tracking model."""

    job_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:16])
    prompt: str
    status: JobStatus = JobStatus.QUEUED
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    current_stage: str = ""
    error: Optional[str] = None
    result: Optional[VideoResult] = None

    # Pipeline intermediate state
    shot_plan: Optional[ShotPlan] = None
    keyframe_sets: list[KeyframeSet] = Field(default_factory=list)
    interpolation_results: list[InterpolationResult] = Field(default_factory=list)


class PipelineConfig(BaseModel):
    """Runtime configuration for the full pipeline."""

    # Planner
    planner_model: str = "gpt-4"
    planner_api_base: str = "https://api.openai.com/v1"
    planner_max_retries: int = 3
    max_shots: int = 6

    # Diffusion
    diffusion_model_id: str = "stabilityai/stable-diffusion-2-1"
    batch_size: int = 4
    num_inference_steps: int = 30
    guidance_scale: float = 7.5
    fp16: bool = True
    compile_unet: bool = True
    use_xformers: bool = True

    # Interpolation
    interpolation_model: str = "rife-v4.6"
    target_fps: int = 24
    recursive_passes: int = 3
    temporal_smooth: bool = True

    # Video
    codec: str = "libx264"
    crf: int = 18
    resolution: tuple[int, int] = (512, 512)
    audio_enabled: bool = True

    # API
    redis_url: str = "redis://localhost:6379"
    max_workers: int = 2
    max_concurrent_jobs: int = 4
