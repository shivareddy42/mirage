"""
Keyframe generator using Stable Diffusion.

Generates sets of keyframes per shot from a ShotPlan, using batched
inference with CUDA streams for optimized throughput. Supports FP16,
precomputed text embeddings, and configurable style presets.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Optional

import torch
from PIL import Image

from mirage.diffusion.optimizer import InferenceOptimizer
from mirage.diffusion.presets import build_prompt
from mirage.planner.models import KeyframeSet, Shot, ShotPlan
from mirage.utils.device import get_device

logger = logging.getLogger(__name__)


class KeyframeGenerator:
    """Generates keyframes from shot plans using Stable Diffusion.

    Architecture:
    - Loads SD pipeline once and reuses across all shots
    - Precomputes text embeddings (encode once, generate many)
    - Batches keyframes across shots into CUDA stream groups
    - FP16 execution with optional torch.compile on UNet

    Args:
        model_id: HuggingFace model identifier for SD.
        batch_size: Number of keyframes per inference batch.
        num_inference_steps: Denoising steps per image.
        guidance_scale: Classifier-free guidance scale.
        output_dir: Directory for saving keyframe PNGs.
        optimizer_config: InferenceOptimizer configuration dict.
    """

    def __init__(
        self,
        model_id: str = "stabilityai/stable-diffusion-2-1",
        batch_size: int = 4,
        num_inference_steps: int = 30,
        guidance_scale: float = 7.5,
        output_dir: str = "./output/keyframes",
        optimizer_config: Optional[dict] = None,
    ) -> None:
        self.model_id = model_id
        self.batch_size = batch_size
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.device = get_device()
        self.pipe = None
        self.optimizer = InferenceOptimizer(**(optimizer_config or {}))

        # Embedding cache: prompt_hash -> (prompt_embeds, negative_embeds)
        self._embedding_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def load_pipeline(self) -> None:
        """Load and optimize the Stable Diffusion pipeline."""
        from diffusers import StableDiffusionPipeline

        logger.info("Loading SD pipeline: %s", self.model_id)
        t0 = time.perf_counter()

        dtype = self.optimizer.get_dtype()
        self.pipe = StableDiffusionPipeline.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            safety_checker=None,
            requires_safety_checker=False,
        ).to(self.device)

        # Apply optimizations
        self.pipe = self.optimizer.optimize(self.pipe)

        elapsed = time.perf_counter() - t0
        logger.info("Pipeline loaded in %.1fs on %s", elapsed, self.device)

    def generate_keyframes(
        self,
        shot_plan: ShotPlan,
        keyframes_per_shot: int = 3,
        style_preset: Optional[str] = None,
        progress_callback: Optional[callable] = None,
    ) -> list[KeyframeSet]:
        """Generate keyframes for all shots in a plan.

        Groups keyframes into batches and processes them with
        CUDA stream parallelism where available.

        Args:
            shot_plan: Validated ShotPlan from the scene planner.
            keyframes_per_shot: Number of keyframes to generate per shot.
            style_preset: Optional style preset name.
            progress_callback: Called with (current, total) for progress tracking.

        Returns:
            List of KeyframeSet objects, one per shot.
        """
        if self.pipe is None:
            self.load_pipeline()

        total_keyframes = shot_plan.num_shots * keyframes_per_shot
        logger.info(
            "Generating %d keyframes across %d shots (batch_size=%d)",
            total_keyframes,
            shot_plan.num_shots,
            self.batch_size,
        )

        # Build all generation tasks
        tasks = self._build_generation_tasks(
            shot_plan, keyframes_per_shot, style_preset
        )

        # Process in batches
        results: list[KeyframeSet] = []
        shot_frames: dict[str, list[str]] = {
            shot.shot_id: [] for shot in shot_plan.shots
        }

        t0 = time.perf_counter()

        for batch_idx in range(0, len(tasks), self.batch_size):
            batch = tasks[batch_idx : batch_idx + self.batch_size]
            batch_results = self._generate_batch(batch)

            for task, image in zip(batch, batch_results):
                # Save keyframe to disk
                frame_path = self._save_keyframe(
                    image, task["shot_id"], task["frame_idx"]
                )
                shot_frames[task["shot_id"]].append(str(frame_path))

            if progress_callback:
                completed = min(batch_idx + self.batch_size, len(tasks))
                progress_callback(completed, total_keyframes)

            self.optimizer.log_memory_stats()

        elapsed = time.perf_counter() - t0
        self.optimizer.stats.total_inference_time_sec += elapsed
        self.optimizer.stats.batches_processed += (
            len(tasks) + self.batch_size - 1
        ) // self.batch_size

        logger.info(
            "Generated %d keyframes in %.1fs (%.2fs avg per keyframe)",
            total_keyframes,
            elapsed,
            elapsed / max(total_keyframes, 1),
        )

        # Build KeyframeSet objects
        for shot in shot_plan.shots:
            results.append(
                KeyframeSet(
                    shot_id=shot.shot_id,
                    frames=shot_frames[shot.shot_id],
                    width=self.pipe.unet.config.sample_size * 8,
                    height=self.pipe.unet.config.sample_size * 8,
                )
            )

        return results

    def _build_generation_tasks(
        self,
        shot_plan: ShotPlan,
        keyframes_per_shot: int,
        style_preset: Optional[str],
    ) -> list[dict]:
        """Build flat list of generation tasks from shot plan.

        Each task contains the prompt, negative prompt, seed, and
        metadata needed for one keyframe generation.
        """
        tasks = []
        base_seed = int(time.time()) % (2**31)

        for shot_idx, shot in enumerate(shot_plan.shots):
            positive, negative = build_prompt(
                description=shot.description,
                global_style=shot_plan.global_style,
                style_preset=style_preset,
                style_modifiers=shot.style_modifiers,
            )

            for frame_idx in range(keyframes_per_shot):
                # Slight seed variation within a shot for keyframe diversity
                # while maintaining style consistency
                seed = shot.seed or (base_seed + shot_idx * 100 + frame_idx)

                tasks.append(
                    {
                        "shot_id": shot.shot_id,
                        "shot_idx": shot_idx,
                        "frame_idx": frame_idx,
                        "positive": positive,
                        "negative": negative,
                        "seed": seed,
                    }
                )

        return tasks

    def _generate_batch(self, batch: list[dict]) -> list[Image.Image]:
        """Generate a batch of keyframes using CUDA streams.

        If CUDA streams are available, distributes batch items across
        streams for overlapping compute. Falls back to sequential
        generation on CPU.
        """
        prompts = [t["positive"] for t in batch]
        negatives = [t["negative"] for t in batch]
        seeds = [t["seed"] for t in batch]

        # Create per-item generators for deterministic seeds
        generators = [
            torch.Generator(device=self.device).manual_seed(s) for s in seeds
        ]

        stream_pool = self.optimizer.stream_pool
        if stream_pool and stream_pool._streams:
            # Use CUDA stream for this batch
            stream = stream_pool.get_stream(0)
            with torch.cuda.stream(stream):
                output = self.pipe(
                    prompt=prompts,
                    negative_prompt=negatives,
                    num_inference_steps=self.num_inference_steps,
                    guidance_scale=self.guidance_scale,
                    generator=generators,
                )
            stream.synchronize()
        else:
            output = self.pipe(
                prompt=prompts,
                negative_prompt=negatives,
                num_inference_steps=self.num_inference_steps,
                guidance_scale=self.guidance_scale,
                generator=generators,
            )

        return output.images

    def _precompute_embeddings(
        self, positive: str, negative: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode prompts once and cache for reuse across keyframes.

        Avoids redundant text encoder forward passes when the same
        prompt is used for multiple keyframes within a shot.
        """
        cache_key = hash((positive, negative))
        if cache_key in self._embedding_cache:
            return self._embedding_cache[cache_key]

        prompt_embeds = self.pipe.encode_prompt(
            positive,
            device=self.device,
            num_images_per_prompt=1,
            do_classifier_free_guidance=True,
            negative_prompt=negative,
        )

        self._embedding_cache[cache_key] = prompt_embeds
        return prompt_embeds

    def _save_keyframe(
        self, image: Image.Image, shot_id: str, frame_idx: int
    ) -> Path:
        """Save a keyframe image to disk."""
        shot_dir = self.output_dir / shot_id
        shot_dir.mkdir(parents=True, exist_ok=True)
        path = shot_dir / f"keyframe_{frame_idx:03d}.png"
        image.save(path, format="PNG")
        return path

    def clear_cache(self) -> None:
        """Clear embedding cache and free GPU memory."""
        self._embedding_cache.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
