"""Tests for the LLM-based scene planner."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

import pytest

from mirage.planner.models import CameraAngle, Shot, ShotPlan, TransitionType
from mirage.planner.scene_planner import PlannerError, ScenePlanner


@pytest.fixture
def planner() -> ScenePlanner:
    return ScenePlanner(
        model="test-model",
        api_base="http://localhost:8000/v1",
        api_key="test-key",
        max_retries=2,
        max_shots=4,
    )


@pytest.fixture
def valid_llm_response() -> str:
    return json.dumps(
        {
            "global_style": "cinematic, warm golden hour lighting",
            "shots": [
                {
                    "description": "Wide establishing shot of a cherry blossom forest, petals drifting in warm golden light",
                    "camera_angle": "wide",
                    "camera_movement": "static",
                    "duration_sec": 3.0,
                    "transition": "cut",
                    "audio_cue": "wind",
                    "style_modifiers": ["volumetric light", "shallow depth of field"],
                },
                {
                    "description": "Medium tracking shot of a samurai walking through trees, armor glinting",
                    "camera_angle": "medium",
                    "camera_movement": "tracking",
                    "duration_sec": 3.0,
                    "transition": "dissolve",
                    "audio_cue": "footsteps",
                    "style_modifiers": ["motion blur"],
                },
                {
                    "description": "Close-up of the samurai's face, cherry petals on shoulder, contemplative expression",
                    "camera_angle": "close_up",
                    "camera_movement": "static",
                    "duration_sec": 2.0,
                    "transition": "fade_black",
                    "audio_cue": None,
                    "style_modifiers": [],
                },
            ],
        }
    )


class TestScenePlanner:
    def test_parse_valid_response(
        self, planner: ScenePlanner, valid_llm_response: str
    ) -> None:
        plan = planner._parse_response(
            valid_llm_response, "A samurai in a forest"
        )

        assert isinstance(plan, ShotPlan)
        assert plan.num_shots == 3
        assert plan.total_duration_sec == 8.0
        assert plan.global_style == "cinematic, warm golden hour lighting"

    def test_parse_shot_details(
        self, planner: ScenePlanner, valid_llm_response: str
    ) -> None:
        plan = planner._parse_response(valid_llm_response, "test")

        shot0 = plan.shots[0]
        assert shot0.camera_angle == CameraAngle.WIDE
        assert shot0.duration_sec == 3.0
        assert shot0.audio_cue == "wind"
        assert "volumetric light" in shot0.style_modifiers

        shot1 = plan.shots[1]
        assert shot1.transition == TransitionType.DISSOLVE

    def test_parse_strips_markdown_fences(self, planner: ScenePlanner) -> None:
        raw = '```json\n{"global_style": "", "shots": [{"description": "A wide shot of the ocean at dawn", "duration_sec": 3.0}]}\n```'
        plan = planner._parse_response(raw, "test")
        assert plan.num_shots == 1

    def test_parse_truncates_excess_shots(self, planner: ScenePlanner) -> None:
        shots = [
            {"description": f"Shot {i} — a detailed visual scene description for testing", "duration_sec": 2.0}
            for i in range(8)
        ]
        raw = json.dumps({"global_style": "", "shots": shots})
        plan = planner._parse_response(raw, "test")
        assert plan.num_shots == 4  # max_shots = 4

    def test_parse_empty_shots_raises(self, planner: ScenePlanner) -> None:
        raw = json.dumps({"global_style": "", "shots": []})
        with pytest.raises(ValueError, match="empty shot list"):
            planner._parse_response(raw, "test")

    def test_parse_invalid_json_raises(self, planner: ScenePlanner) -> None:
        with pytest.raises(json.JSONDecodeError):
            planner._parse_response("not json at all", "test")

    @patch.object(ScenePlanner, "_call_llm")
    def test_plan_success(
        self,
        mock_llm: MagicMock,
        planner: ScenePlanner,
        valid_llm_response: str,
    ) -> None:
        mock_llm.return_value = valid_llm_response

        plan = planner.plan("A samurai in a forest")

        assert plan.num_shots == 3
        mock_llm.assert_called_once()

    @patch.object(ScenePlanner, "_call_llm")
    def test_plan_retries_on_invalid_json(
        self,
        mock_llm: MagicMock,
        planner: ScenePlanner,
        valid_llm_response: str,
    ) -> None:
        mock_llm.side_effect = ["invalid json", valid_llm_response]

        plan = planner.plan("A samurai in a forest")

        assert plan.num_shots == 3
        assert mock_llm.call_count == 2

    @patch.object(ScenePlanner, "_call_llm")
    def test_plan_raises_after_max_retries(
        self,
        mock_llm: MagicMock,
        planner: ScenePlanner,
    ) -> None:
        mock_llm.return_value = "invalid json"

        with pytest.raises(PlannerError, match="failed after 2 attempts"):
            planner.plan("A samurai in a forest")


class TestShotModel:
    def test_shot_defaults(self) -> None:
        shot = Shot(description="A wide aerial shot of a mountainous landscape at dawn")
        assert shot.camera_angle == CameraAngle.MEDIUM
        assert shot.duration_sec == 3.0
        assert shot.transition == TransitionType.CUT
        assert shot.style_modifiers == []

    def test_shot_duration_bounds(self) -> None:
        with pytest.raises(Exception):
            Shot(description="A short test shot for validation", duration_sec=0.5)
        with pytest.raises(Exception):
            Shot(description="A short test shot for validation", duration_sec=15.0)

    def test_shot_description_min_length(self) -> None:
        with pytest.raises(Exception):
            Shot(description="too short")

    def test_style_modifiers_limit(self) -> None:
        with pytest.raises(Exception):
            Shot(
                description="A test shot with too many style modifiers for validation",
                style_modifiers=["mod"] * 11,
            )


class TestShotPlan:
    def test_total_duration_computed(self) -> None:
        plan = ShotPlan(
            original_prompt="test",
            shots=[
                Shot(description="Wide establishing shot of a city skyline at dusk", duration_sec=3.0),
                Shot(description="Medium shot of people walking through a busy market", duration_sec=4.0),
            ],
        )
        assert plan.total_duration_sec == 7.0

    def test_num_shots_property(self) -> None:
        plan = ShotPlan(
            original_prompt="test",
            shots=[
                Shot(description="A sweeping landscape shot of rolling green hills at sunrise"),
            ],
        )
        assert plan.num_shots == 1
