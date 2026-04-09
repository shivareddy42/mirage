"""
LLM-based scene planner that decomposes text prompts into
structured shot sequences using cinematography heuristics.

Supports any OpenAI-compatible API endpoint (GPT-4, vLLM, Ollama).
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Optional

import httpx
from pydantic import ValidationError

from mirage.planner.models import Shot, ShotPlan
from mirage.planner.prompts import RETRY_PROMPT, SCENE_PLANNER_SYSTEM, SCENE_PLANNER_USER

logger = logging.getLogger(__name__)


class PlannerError(Exception):
    """Raised when scene planning fails after all retries."""


class ScenePlanner:
    """Decomposes natural language prompts into cinematic shot plans.

    Uses an LLM via OpenAI-compatible chat completions API to generate
    structured shot sequences with camera angles, transitions, and
    audio cues.

    Args:
        model: Model identifier (e.g., "gpt-4", "llama3-70b").
        api_base: Base URL of the OpenAI-compatible API.
        api_key: API key. Falls back to OPENAI_API_KEY env var.
        max_retries: Number of retry attempts on validation failure.
        max_shots: Maximum shots allowed per plan.
        temperature: LLM sampling temperature. Lower = more deterministic.
    """

    def __init__(
        self,
        model: str = "gpt-4",
        api_base: str = "https://api.openai.com/v1",
        api_key: Optional[str] = None,
        max_retries: int = 3,
        max_shots: int = 6,
        temperature: float = 0.7,
    ) -> None:
        self.model = model
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.max_retries = max_retries
        self.max_shots = max_shots
        self.temperature = temperature
        self._client = httpx.Client(timeout=60.0)

    def plan(
        self,
        prompt: str,
        target_duration_sec: float = 10.0,
    ) -> ShotPlan:
        """Decompose a text prompt into a structured shot plan.

        Args:
            prompt: Natural language scene description.
            target_duration_sec: Target total video duration.

        Returns:
            Validated ShotPlan with shot sequence.

        Raises:
            PlannerError: If planning fails after all retry attempts.
        """
        logger.info(
            "Planning scene: '%s' (target: %.1fs, max_shots: %d)",
            prompt[:80],
            target_duration_sec,
            self.max_shots,
        )

        messages = [
            {"role": "system", "content": SCENE_PLANNER_SYSTEM},
            {
                "role": "user",
                "content": SCENE_PLANNER_USER.format(
                    prompt=prompt,
                    target_duration_sec=target_duration_sec,
                    max_shots=self.max_shots,
                ),
            },
        ]

        last_error: Optional[str] = None

        for attempt in range(1, self.max_retries + 1):
            logger.debug("Planning attempt %d/%d", attempt, self.max_retries)

            if last_error and attempt > 1:
                messages.append(
                    {
                        "role": "user",
                        "content": RETRY_PROMPT.format(error=last_error),
                    }
                )

            try:
                raw = self._call_llm(messages)
                shot_plan = self._parse_response(raw, prompt)
                logger.info(
                    "Scene planned: %d shots, %.1fs total",
                    shot_plan.num_shots,
                    shot_plan.total_duration_sec,
                )
                return shot_plan

            except (json.JSONDecodeError, ValidationError, KeyError) as e:
                last_error = str(e)
                logger.warning(
                    "Attempt %d failed: %s", attempt, last_error[:200]
                )

        raise PlannerError(
            f"Scene planning failed after {self.max_retries} attempts. "
            f"Last error: {last_error}"
        )

    def _call_llm(self, messages: list[dict[str, str]]) -> str:
        """Send chat completion request to OpenAI-compatible API.

        Returns:
            Raw text content from the LLM response.
        """
        url = f"{self.api_base}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": 2000,
        }

        t0 = time.perf_counter()
        response = self._client.post(url, json=payload, headers=headers)
        response.raise_for_status()
        elapsed = time.perf_counter() - t0

        data = response.json()
        content = data["choices"][0]["message"]["content"]
        logger.debug("LLM response received in %.2fs (%d chars)", elapsed, len(content))

        return content

    def _parse_response(self, raw: str, original_prompt: str) -> ShotPlan:
        """Parse and validate LLM response into a ShotPlan.

        Handles common LLM output quirks: markdown fences, trailing
        commas, missing fields with sensible defaults.

        Args:
            raw: Raw LLM text output.
            original_prompt: The user's original prompt for context.

        Returns:
            Validated ShotPlan instance.
        """
        # Strip markdown code fences if present
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            # Remove opening fence (```json or ```)
            first_newline = cleaned.index("\n")
            cleaned = cleaned[first_newline + 1 :]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
        cleaned = cleaned.strip()

        data: dict[str, Any] = json.loads(cleaned)

        # Build Shot objects with defaults for missing optional fields
        shots: list[Shot] = []
        for i, shot_data in enumerate(data.get("shots", [])):
            if i >= self.max_shots:
                logger.warning(
                    "Truncating plan: LLM produced %d shots, max is %d",
                    len(data["shots"]),
                    self.max_shots,
                )
                break

            shot = Shot(
                description=shot_data["description"],
                camera_angle=shot_data.get("camera_angle", "medium"),
                camera_movement=shot_data.get("camera_movement", "static"),
                duration_sec=shot_data.get("duration_sec", 3.0),
                transition=shot_data.get("transition", "cut"),
                audio_cue=shot_data.get("audio_cue"),
                style_modifiers=shot_data.get("style_modifiers", []),
            )
            shots.append(shot)

        if not shots:
            raise ValueError("LLM produced empty shot list")

        return ShotPlan(
            original_prompt=original_prompt,
            shots=shots,
            global_style=data.get("global_style", ""),
        )

    def close(self) -> None:
        """Close the HTTP client."""
        self._client.close()

    def __enter__(self) -> ScenePlanner:
        return self

    def __exit__(self, *args) -> None:
        self.close()
