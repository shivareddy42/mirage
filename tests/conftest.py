"""Shared test fixtures for the Mirage test suite."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from mirage.planner.models import (
    CameraAngle,
    CameraMovement,
    KeyframeSet,
    PipelineConfig,
    Shot,
    ShotPlan,
    TransitionType,
)


@pytest.fixture
def sample_shot() -> Shot:
    """A single valid shot for testing."""
    return Shot(
        description="Wide establishing shot of a cherry blossom forest with golden light filtering through canopy",
        camera_angle=CameraAngle.WIDE,
        camera_movement=CameraMovement.STATIC,
        duration_sec=3.0,
        transition=TransitionType.CUT,
        audio_cue="wind",
        style_modifiers=["volumetric light"],
    )


@pytest.fixture
def sample_shot_plan(sample_shot: Shot) -> ShotPlan:
    """A multi-shot plan for testing."""
    return ShotPlan(
        original_prompt="A samurai walks through a cherry blossom forest at sunset",
        shots=[
            sample_shot,
            Shot(
                description="Medium tracking shot of samurai walking through falling petals, armor catching light",
                camera_angle=CameraAngle.MEDIUM,
                camera_movement=CameraMovement.TRACKING,
                duration_sec=3.0,
                transition=TransitionType.DISSOLVE,
                audio_cue="footsteps",
            ),
            Shot(
                description="Close-up of samurai face with cherry blossom petals resting on shoulder",
                camera_angle=CameraAngle.CLOSE_UP,
                camera_movement=CameraMovement.DOLLY_IN,
                duration_sec=2.0,
                transition=TransitionType.CUT,
            ),
            Shot(
                description="Wide pull-back showing samurai receding into the forest as the sun sets",
                camera_angle=CameraAngle.WIDE,
                camera_movement=CameraMovement.DOLLY_OUT,
                duration_sec=2.0,
                transition=TransitionType.FADE_BLACK,
                audio_cue="music_swell",
            ),
        ],
        global_style="cinematic, golden hour, 35mm film grain",
    )


@pytest.fixture
def sample_keyframe_set(tmp_path: Path) -> KeyframeSet:
    """A KeyframeSet with dummy PNG files for testing."""
    from PIL import Image

    shot_dir = tmp_path / "test_shot"
    shot_dir.mkdir()

    frames = []
    for i in range(3):
        path = shot_dir / f"keyframe_{i:03d}.png"
        img = Image.new("RGB", (512, 512), color=(i * 80, 100, 200))
        img.save(path)
        frames.append(str(path))

    return KeyframeSet(
        shot_id="test_shot",
        frames=frames,
        width=512,
        height=512,
    )


@pytest.fixture
def default_config() -> PipelineConfig:
    """Default pipeline configuration for testing."""
    return PipelineConfig(
        planner_model="gpt-4",
        diffusion_model_id="stabilityai/stable-diffusion-2-1",
        batch_size=2,
        num_inference_steps=10,
        fp16=False,
        compile_unet=False,
        use_xformers=False,
        target_fps=12,
        recursive_passes=1,
    )


@pytest.fixture
def tmp_output_dir(tmp_path: Path) -> Path:
    """Temporary output directory for test artifacts."""
    out = tmp_path / "output"
    out.mkdir()
    return out


@pytest.fixture
def mock_llm_response() -> str:
    """Valid LLM JSON response for planner tests."""
    return json.dumps(
        {
            "global_style": "cinematic, golden hour, 35mm film grain",
            "shots": [
                {
                    "description": "Wide establishing shot of a cherry blossom forest with golden light filtering through canopy",
                    "camera_angle": "wide",
                    "camera_movement": "static",
                    "duration_sec": 3.0,
                    "transition": "cut",
                    "audio_cue": "wind",
                    "style_modifiers": ["volumetric light"],
                },
                {
                    "description": "Medium shot of a samurai walking through a path of falling petals with light catching the armor",
                    "camera_angle": "medium",
                    "duration_sec": 3.0,
                    "transition": "dissolve",
                },
            ],
        }
    )
