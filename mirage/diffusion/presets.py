"""
Predefined style presets and negative prompt templates
for Stable Diffusion keyframe generation.
"""

NEGATIVE_PROMPTS: dict[str, str] = {
    "default": (
        "blurry, low quality, low resolution, watermark, text, logo, "
        "oversaturated, underexposed, overexposed, duplicate, morbid, "
        "mutilated, poorly drawn face, deformed, bad anatomy, bad proportions, "
        "extra limbs, disfigured, gross proportions, malformed limbs, "
        "missing arms, missing legs, extra arms, extra legs, fused fingers, "
        "too many fingers, long neck, username, error, jpeg artifacts"
    ),
    "photorealistic": (
        "cartoon, anime, illustration, painting, drawing, art, sketch, "
        "3d render, cgi, blurry, low quality, watermark, text, logo, "
        "oversaturated, bad anatomy, deformed, disfigured"
    ),
    "anime": (
        "photorealistic, photo, 3d render, blurry, low quality, watermark, "
        "text, bad anatomy, extra limbs, poorly drawn, ugly, tiling"
    ),
}


STYLE_PRESETS: dict[str, dict[str, str]] = {
    "cinematic": {
        "prompt_prefix": (
            "cinematic film still, 35mm, shallow depth of field, "
            "anamorphic lens flare, color graded, high detail"
        ),
        "negative_key": "default",
    },
    "anime": {
        "prompt_prefix": (
            "anime key visual, studio ghibli style, detailed background, "
            "dramatic lighting, vivid colors, clean linework"
        ),
        "negative_key": "anime",
    },
    "photorealistic": {
        "prompt_prefix": (
            "DSLR photo, ultra realistic, 8k uhd, sharp focus, "
            "natural lighting, high dynamic range"
        ),
        "negative_key": "photorealistic",
    },
    "oil_painting": {
        "prompt_prefix": (
            "oil painting on canvas, thick impasto brushstrokes, "
            "rich colors, museum quality, dramatic chiaroscuro lighting"
        ),
        "negative_key": "default",
    },
    "cyberpunk": {
        "prompt_prefix": (
            "cyberpunk, neon lights, rain-slicked streets, holographic ads, "
            "dark atmosphere, blade runner aesthetic, volumetric fog"
        ),
        "negative_key": "default",
    },
    "watercolor": {
        "prompt_prefix": (
            "watercolor painting, soft washes, visible paper texture, "
            "delicate brushwork, muted pastel palette, ethereal atmosphere"
        ),
        "negative_key": "default",
    },
}


def build_prompt(
    description: str,
    global_style: str = "",
    style_preset: str | None = None,
    style_modifiers: list[str] | None = None,
) -> tuple[str, str]:
    """Assemble the full positive and negative prompts for SD.

    Args:
        description: Shot-level visual description.
        global_style: Plan-level style prefix for consistency.
        style_preset: Optional preset name from STYLE_PRESETS.
        style_modifiers: Additional prompt tokens.

    Returns:
        Tuple of (positive_prompt, negative_prompt).
    """
    parts: list[str] = []

    if style_preset and style_preset in STYLE_PRESETS:
        preset = STYLE_PRESETS[style_preset]
        parts.append(preset["prompt_prefix"])
        neg_key = preset["negative_key"]
    else:
        neg_key = "default"

    if global_style:
        parts.append(global_style)

    parts.append(description)

    if style_modifiers:
        parts.extend(style_modifiers)

    positive = ", ".join(p.strip() for p in parts if p.strip())
    negative = NEGATIVE_PROMPTS.get(neg_key, NEGATIVE_PROMPTS["default"])

    return positive, negative
