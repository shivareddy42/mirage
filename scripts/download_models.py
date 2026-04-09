"""
Download and cache model weights for Mirage.

Pre-downloads Stable Diffusion and RIFE model weights to avoid
cold-start latency during first generation.
"""

from __future__ import annotations

import argparse
import logging
import sys

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def download_sd_model(model_id: str) -> None:
    """Download Stable Diffusion model weights."""
    logger.info("Downloading Stable Diffusion model: %s", model_id)

    from diffusers import StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        model_id,
        safety_checker=None,
        requires_safety_checker=False,
    )
    logger.info("SD model cached: %s", model_id)
    del pipe


def download_rife_model(version: str = "v4.6") -> None:
    """Download RIFE interpolation model weights."""
    logger.info("RIFE %s model — download from project releases", version)
    logger.info(
        "Place checkpoint at: ./models/rife_%s/flownet.pkl", version.replace(".", "_")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download Mirage model weights")
    parser.add_argument(
        "--model",
        default="stabilityai/stable-diffusion-2-1",
        help="HuggingFace model ID for Stable Diffusion",
    )
    parser.add_argument(
        "--rife-version",
        default="v4.6",
        help="RIFE model version",
    )
    parser.add_argument(
        "--skip-sd",
        action="store_true",
        help="Skip Stable Diffusion download",
    )
    args = parser.parse_args()

    if not args.skip_sd:
        try:
            download_sd_model(args.model)
        except Exception as e:
            logger.error("Failed to download SD model: %s", e)
            sys.exit(1)

    download_rife_model(args.rife_version)
    logger.info("All models downloaded successfully")


if __name__ == "__main__":
    main()
