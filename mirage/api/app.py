"""
Gradio web interface for Mirage video generation.

Provides a text prompt input, generation controls, real-time
progress bar with stage indicators, and an inline video player.
Supports both synchronous (direct) and async (Redis queue) modes.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Optional

import gradio as gr

from mirage.api.progress import ProgressTracker
from mirage.diffusion.presets import STYLE_PRESETS
from mirage.pipeline import MiragePipeline
from mirage.utils.logging import setup_logging

logger = logging.getLogger(__name__)

# Global pipeline instance (loaded once)
_pipeline: Optional[MiragePipeline] = None
_tracker: Optional[ProgressTracker] = None


def get_pipeline() -> MiragePipeline:
    """Get or create the global pipeline instance."""
    global _pipeline
    if _pipeline is None:
        config_path = os.getenv("MIRAGE_CONFIG", None)
        _pipeline = MiragePipeline.from_config(config_path)
    return _pipeline


def get_tracker() -> ProgressTracker:
    """Get or create the global progress tracker."""
    global _tracker
    if _tracker is None:
        pipeline = get_pipeline()
        _tracker = ProgressTracker(redis_url=pipeline.config.redis_url)
    return _tracker


def generate_video(
    prompt: str,
    duration: float,
    style_preset: str,
    num_steps: int,
    guidance_scale: float,
    seed: int,
    progress: gr.Progress = gr.Progress(),
) -> str:
    """Gradio handler for video generation.

    Runs the pipeline synchronously with progress updates
    streamed to the Gradio progress bar.

    Args:
        prompt: Scene description text.
        duration: Target video duration in seconds.
        style_preset: Style preset name or "none".
        num_steps: SD inference steps.
        guidance_scale: Classifier-free guidance scale.
        seed: Random seed (-1 for random).
        progress: Gradio progress tracker.

    Returns:
        Path to generated video file.
    """
    if not prompt.strip():
        raise gr.Error("Please enter a scene description")

    pipeline = get_pipeline()

    # Apply overrides
    pipeline.config.num_inference_steps = num_steps
    pipeline.config.guidance_scale = guidance_scale

    style = style_preset if style_preset != "none" else None

    stage_names = {
        "planning": "🎬 Decomposing scene into shots...",
        "generating": "🎨 Generating keyframes...",
        "interpolating": "🔄 Interpolating frames...",
        "assembling": "📦 Assembling final video...",
        "complete": "✅ Done!",
    }

    def progress_callback(stage: str, pct: float) -> None:
        desc = stage_names.get(stage, stage)
        progress(pct, desc=desc)

    result = pipeline.generate(
        prompt=prompt,
        target_duration_sec=duration,
        style_preset=style,
        progress_callback=progress_callback,
    )

    return result.video_path


def create_app() -> gr.Blocks:
    """Create the Gradio application.

    Returns:
        Configured gr.Blocks application ready to launch.
    """
    style_choices = ["none"] + list(STYLE_PRESETS.keys())

    with gr.Blocks(
        title="Mirage — AI Video Generation",
        theme=gr.themes.Soft(
            primary_hue="indigo",
            secondary_hue="slate",
        ),
        css="""
        .main-title {
            text-align: center;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 2.5em;
            font-weight: 800;
            margin-bottom: 0;
        }
        .subtitle {
            text-align: center;
            color: #666;
            margin-top: 0;
        }
        """,
    ) as app:
        gr.HTML(
            """
            <h1 class="main-title">Mirage</h1>
            <p class="subtitle">AI Video Generation Pipeline — Text → Shots → Keyframes → Video</p>
            """
        )

        with gr.Row():
            with gr.Column(scale=2):
                prompt_input = gr.Textbox(
                    label="Scene Description",
                    placeholder="A samurai walks through a cherry blossom forest at sunset...",
                    lines=3,
                    max_lines=5,
                )

                with gr.Row():
                    generate_btn = gr.Button(
                        "🎬 Generate Video",
                        variant="primary",
                        size="lg",
                    )

                with gr.Accordion("Advanced Settings", open=False):
                    with gr.Row():
                        duration_slider = gr.Slider(
                            minimum=3,
                            maximum=30,
                            value=10,
                            step=1,
                            label="Duration (seconds)",
                        )
                        style_dropdown = gr.Dropdown(
                            choices=style_choices,
                            value="cinematic",
                            label="Style Preset",
                        )

                    with gr.Row():
                        steps_slider = gr.Slider(
                            minimum=10,
                            maximum=50,
                            value=30,
                            step=5,
                            label="Inference Steps",
                        )
                        guidance_slider = gr.Slider(
                            minimum=1.0,
                            maximum=15.0,
                            value=7.5,
                            step=0.5,
                            label="Guidance Scale",
                        )

                    seed_input = gr.Number(
                        value=-1,
                        label="Seed (-1 for random)",
                        precision=0,
                    )

            with gr.Column(scale=3):
                video_output = gr.Video(
                    label="Generated Video",
                    autoplay=True,
                    show_download_button=True,
                )

        # Examples
        gr.Examples(
            examples=[
                ["A samurai walks through a cherry blossom forest at sunset"],
                ["Underwater coral reef teeming with colorful tropical fish"],
                ["Cyberpunk city street at night, neon signs reflecting in rain puddles"],
                ["Hot air balloons floating over Cappadocia at golden hour"],
                ["A lone astronaut exploring an alien desert with two suns setting"],
            ],
            inputs=prompt_input,
            label="Example Prompts",
        )

        # Event binding
        generate_btn.click(
            fn=generate_video,
            inputs=[
                prompt_input,
                duration_slider,
                style_dropdown,
                steps_slider,
                guidance_slider,
                seed_input,
            ],
            outputs=video_output,
        )

    return app


def launch(
    share: bool = False,
    server_port: int = 7860,
    server_name: str = "0.0.0.0",
) -> None:
    """Launch the Gradio app.

    Args:
        share: Create a public Gradio link.
        server_port: Port to serve on.
        server_name: Host to bind to.
    """
    setup_logging(level="INFO")
    logger.info("Launching Mirage UI on %s:%d", server_name, server_port)

    app = create_app()
    app.queue(max_size=10)
    app.launch(
        share=share,
        server_port=server_port,
        server_name=server_name,
    )


if __name__ == "__main__":
    launch()
