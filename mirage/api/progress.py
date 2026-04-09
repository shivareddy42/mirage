"""
Progress tracking and WebSocket streaming for generation jobs.

Provides real-time stage updates and percentage progress to the
Gradio UI via a Redis-backed pubsub channel.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class ProgressUpdate:
    """Single progress update event."""

    job_id: str
    stage: str
    progress: float  # 0.0 to 1.0
    message: str = ""
    timestamp: float = field(default_factory=time.time)

    def to_json(self) -> str:
        return json.dumps(
            {
                "job_id": self.job_id,
                "stage": self.stage,
                "progress": round(self.progress, 3),
                "message": self.message,
                "timestamp": self.timestamp,
            }
        )

    @classmethod
    def from_json(cls, data: str) -> ProgressUpdate:
        d = json.loads(data)
        return cls(**d)


class ProgressTracker:
    """Tracks and broadcasts generation progress.

    In Redis mode, publishes updates to a pubsub channel that
    the Gradio frontend subscribes to. In local mode, stores
    updates in memory for polling.

    Args:
        redis_url: Redis connection URL. If None, uses local mode.
    """

    def __init__(self, redis_url: Optional[str] = None) -> None:
        self.redis_url = redis_url
        self._redis = None
        self._local_store: dict[str, list[ProgressUpdate]] = {}

        if redis_url:
            try:
                import redis

                self._redis = redis.from_url(redis_url)
                self._redis.ping()
                logger.info("Progress tracker connected to Redis")
            except Exception as e:
                logger.warning("Redis unavailable, using local mode: %s", e)
                self._redis = None

    def update(
        self,
        job_id: str,
        stage: str,
        progress: float,
        message: str = "",
    ) -> None:
        """Publish a progress update.

        Args:
            job_id: Generation job identifier.
            stage: Current pipeline stage name.
            progress: Progress percentage (0.0 to 1.0).
            message: Human-readable status message.
        """
        event = ProgressUpdate(
            job_id=job_id,
            stage=stage,
            progress=progress,
            message=message,
        )

        if self._redis:
            channel = f"mirage:progress:{job_id}"
            self._redis.publish(channel, event.to_json())
            # Also store latest state for polling
            self._redis.setex(
                f"mirage:status:{job_id}", 3600, event.to_json()
            )
        else:
            if job_id not in self._local_store:
                self._local_store[job_id] = []
            self._local_store[job_id].append(event)

        logger.debug(
            "Progress [%s]: %s %.1f%% — %s",
            job_id[:8],
            stage,
            progress * 100,
            message,
        )

    def get_latest(self, job_id: str) -> Optional[ProgressUpdate]:
        """Get the latest progress update for a job.

        Args:
            job_id: Generation job identifier.

        Returns:
            Latest ProgressUpdate, or None if no updates exist.
        """
        if self._redis:
            data = self._redis.get(f"mirage:status:{job_id}")
            if data:
                return ProgressUpdate.from_json(data)
            return None
        else:
            updates = self._local_store.get(job_id, [])
            return updates[-1] if updates else None

    def create_callback(self, job_id: str) -> callable:
        """Create a progress_callback function for pipeline stages.

        Returns a callable compatible with MiragePipeline.generate()'s
        progress_callback parameter.
        """
        stage_messages = {
            "planning": "Decomposing scene into shots...",
            "generating": "Generating keyframes with Stable Diffusion...",
            "interpolating": "Interpolating frames for temporal coherence...",
            "assembling": "Encoding final video with FFmpeg...",
            "complete": "Video generation complete!",
        }

        def callback(stage: str, progress: float) -> None:
            message = stage_messages.get(stage, stage)
            self.update(job_id, stage, progress, message)

        return callback
