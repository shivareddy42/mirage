FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04 AS base

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3-pip \
    ffmpeg \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies
COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[xformers]"

# Download model weights (cached layer)
COPY scripts/download_models.py scripts/
RUN python3 scripts/download_models.py --model stabilityai/stable-diffusion-2-1

# Copy application code
COPY . .

# Create output directories
RUN mkdir -p /app/output/{keyframes,interpolated,videos,audio}

EXPOSE 7860

# Default: launch Gradio UI
CMD ["python3", "-m", "mirage.api.app"]
