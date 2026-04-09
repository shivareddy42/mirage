"""
Redis-backed job worker for asynchronous video generation.

Uses RQ (Redis Queue) to process generation jobs in a worker pool.
Each worker runs a full MiragePipeline instance and processes
jobs sequentially with progress streaming.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

from mirage.api.progress import ProgressTracker
from mirage.pipeline import MiragePipeline
from mirage.planner.models import PipelineConfig

logger = logging.getLogger(__name__)


def process_generation_job(
    job_id: str,
    prompt: str,
    target_duration_sec: float = 10.0,
    style_preset: Optional[str] = None,
    config_path: Optional[str] = None,
) -> dict:
    """RQ job function for video generation.

    This function is enqueued by the Gradio app and executed
    by an RQ worker process. It runs the full pipeline and
    streams progress updates via Redis pubsub.

    Args:
        job_id: Unique job identifier.
        prompt: Text prompt for video generation.
        target_duration_sec: Target video duration.
        style_preset: Optional style preset name.
        config_path: Optional config file path.

    Returns:
        Dict with video_path and metadata on success.
    """
    from mirage.utils.logging import setup_logging

    setup_logging(level="INFO")
    logger.info("Worker processing job %s: '%s'", job_id, prompt[:80])

    # Initialize pipeline
    pipeline = MiragePipeline.from_config(config_path)

    # Set up progress tracking
    redis_url = pipeline.config.redis_url
    tracker = ProgressTracker(redis_url=redis_url)
    callback = tracker.create_callback(job_id)

    try:
        result = pipeline.generate(
            prompt=prompt,
            target_duration_sec=target_duration_sec,
            style_preset=style_preset,
            progress_callback=callback,
        )

        return {
            "status": "complete",
            "video_path": result.video_path,
            "duration_sec": result.duration_sec,
            "file_size_mb": result.file_size_mb,
            "resolution": result.resolution,
            "fps": result.fps,
        }

    except Exception as e:
        logger.error("Job %s failed: %s", job_id, e, exc_info=True)
        tracker.update(job_id, "failed", 0.0, str(e))
        return {
            "status": "failed",
            "error": str(e),
        }


def enqueue_job(
    prompt: str,
    target_duration_sec: float = 10.0,
    style_preset: Optional[str] = None,
    redis_url: str = "redis://localhost:6379",
    config_path: Optional[str] = None,
) -> str:
    """Enqueue a generation job in Redis.

    Args:
        prompt: Text prompt for video generation.
        target_duration_sec: Target video duration.
        style_preset: Optional style preset name.
        redis_url: Redis connection URL.
        config_path: Optional config file path.

    Returns:
        Job ID string for tracking.
    """
    import uuid

    from redis import Redis
    from rq import Queue

    job_id = uuid.uuid4().hex[:16]

    redis_conn = Redis.from_url(redis_url)
    queue = Queue("mirage", connection=redis_conn)

    queue.enqueue(
        process_generation_job,
        job_id=job_id,
        prompt=prompt,
        target_duration_sec=target_duration_sec,
        style_preset=style_preset,
        config_path=config_path,
        job_id_override=job_id,
        job_timeout="30m",
        result_ttl=3600,
    )

    logger.info("Enqueued job %s: '%s'", job_id, prompt[:80])
    return job_id


def start_worker(
    redis_url: str = "redis://localhost:6379",
    num_workers: int = 2,
) -> None:
    """Start RQ worker processes.

    Args:
        redis_url: Redis connection URL.
        num_workers: Number of worker processes to spawn.
    """
    from redis import Redis
    from rq import Worker

    redis_conn = Redis.from_url(redis_url)

    logger.info("Starting %d Mirage workers", num_workers)
    worker = Worker(["mirage"], connection=redis_conn)
    worker.work(burst=False)
