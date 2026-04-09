"""
Configuration management for Mirage.

Loads YAML config files and maps them to PipelineConfig dataclass.
Supports layered configs (default + override) and env var substitution.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import yaml

from mirage.planner.models import PipelineConfig

logger = logging.getLogger(__name__)

_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent.parent / "configs" / "default.yaml"


def load_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> PipelineConfig:
    """Load pipeline configuration from YAML file.

    Loads the default config first, then overlays any user-specified
    config file, then applies programmatic overrides.

    Args:
        config_path: Path to YAML config file. If None, uses default.
        overrides: Dict of key-value overrides applied last.

    Returns:
        Validated PipelineConfig instance.
    """
    # Load default config
    base_data = _load_yaml(_DEFAULT_CONFIG_PATH)

    # Overlay user config if provided
    if config_path:
        user_data = _load_yaml(Path(config_path))
        base_data = _deep_merge(base_data, user_data)

    # Apply env var substitution
    base_data = _substitute_env_vars(base_data)

    # Flatten nested config into PipelineConfig fields
    flat = _flatten_config(base_data)

    # Apply overrides
    if overrides:
        flat.update(overrides)

    config = PipelineConfig(**flat)
    logger.info("Config loaded: %s", config.diffusion_model_id)
    return config


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load and parse a YAML file."""
    if not path.exists():
        logger.warning("Config file not found: %s", path)
        return {}

    with open(path) as f:
        data = yaml.safe_load(f) or {}

    logger.debug("Loaded config: %s (%d keys)", path, len(data))
    return data


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override dict into base dict."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _substitute_env_vars(data: dict) -> dict:
    """Replace ${ENV_VAR} patterns with environment variable values."""
    result = {}
    for key, value in data.items():
        if isinstance(value, dict):
            result[key] = _substitute_env_vars(value)
        elif isinstance(value, str) and value.startswith("${") and value.endswith("}"):
            env_key = value[2:-1]
            result[key] = os.getenv(env_key, value)
        else:
            result[key] = value
    return result


def _flatten_config(data: dict) -> dict:
    """Flatten nested YAML config into PipelineConfig field names.

    Maps YAML structure like:
        planner:
          model: gpt-4
    To:
        planner_model: gpt-4
    """
    flat = {}
    field_map = {
        ("planner", "model"): "planner_model",
        ("planner", "api_base"): "planner_api_base",
        ("planner", "max_retries"): "planner_max_retries",
        ("planner", "max_shots"): "max_shots",
        ("diffusion", "model_id"): "diffusion_model_id",
        ("diffusion", "batch_size"): "batch_size",
        ("diffusion", "num_inference_steps"): "num_inference_steps",
        ("diffusion", "guidance_scale"): "guidance_scale",
        ("diffusion", "fp16"): "fp16",
        ("diffusion", "compile_unet"): "compile_unet",
        ("diffusion", "xformers"): "use_xformers",
        ("interpolation", "model"): "interpolation_model",
        ("interpolation", "target_fps"): "target_fps",
        ("interpolation", "recursive_passes"): "recursive_passes",
        ("interpolation", "temporal_smooth"): "temporal_smooth",
        ("video", "codec"): "codec",
        ("video", "crf"): "crf",
        ("video", "resolution"): "resolution",
        ("video", "audio_enabled"): "audio_enabled",
        ("api", "redis_url"): "redis_url",
        ("api", "max_workers"): "max_workers",
        ("api", "max_concurrent_jobs"): "max_concurrent_jobs",
    }

    for (section, key), field_name in field_map.items():
        if section in data and key in data[section]:
            value = data[section][key]
            if field_name == "resolution" and isinstance(value, list):
                value = tuple(value)
            flat[field_name] = value

    return flat
