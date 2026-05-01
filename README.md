# 🎬 Mirage

> End-to-end AI video generation pipeline with 7.2x speedup over naive baseline.

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![CUDA](https://img.shields.io/badge/CUDA-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Redis](https://img.shields.io/badge/Redis-DC382D?style=flat-square&logo=redis&logoColor=white)](https://redis.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat-square)](LICENSE)

---

## Overview

Mirage is a fully automated video generation pipeline that takes a text prompt from concept to finished video:

1. **LLM Scene Planning** — breaks a prompt into structured scene descriptions
2. **Stable Diffusion Keyframe Generation** — renders keyframes with batched CUDA streams, FP16 precision, and `torch.compile`
3. **RIFE Frame Interpolation** — smoothly interpolates between keyframes at high frame rates
4. **FFmpeg Assembly** — assembles the final video with audio support

Achieves a **7.2x speedup** over a naive single-stream baseline through batched inference, mixed precision, and compiled model execution.

---

## Architecture

```
Text Prompt
    │
    ▼
┌─────────────────────┐
│   LLM Scene Planner │  (structured scene breakdown)
└─────────────────────┘
    │
    ▼
┌─────────────────────────────────────────┐
│   Stable Diffusion Keyframe Generator   │
│   • Batched CUDA streams                │
│   • FP16 mixed precision                │
│   • torch.compile optimization          │
└─────────────────────────────────────────┘
    │
    ▼
┌─────────────────────┐
│   RIFE Interpolator │  (smooth frame interpolation)
└─────────────────────┘
    │
    ▼
┌─────────────────────┐
│   FFmpeg Assembler  │  (final video output)
└─────────────────────┘
```

---

## Performance

| Approach | Time (60-frame video) | Speedup |
|:--|:--|:--|
| Naive (single stream, FP32) | ~142s | 1.0x |
| Batched CUDA streams | ~52s | 2.7x |
| + FP16 precision | ~28s | 5.1x |
| + torch.compile | ~19.7s | **7.2x** |

---

## Features

- **Gradio UI** — browser-based interface for prompt input, parameter tuning, and video preview
- **Redis Queue** — async job queue for handling concurrent generation requests
- **Configurable pipelines** — swap SD models, interpolation ratios, and output resolutions via config files
- **Docker support** — containerized deployment with GPU passthrough
- **Extensible** — modular design for adding new generation backends

---

## Quickstart

### Prerequisites

- Python 3.10+
- CUDA 11.8+ and compatible GPU (8GB+ VRAM recommended)
- Docker (optional)
- Redis

### Install

```bash
git clone https://github.com/shivareddy42/mirage.git
cd mirage
pip install -e .
```

### Run with Docker

```bash
docker-compose up --build
```

### Run locally

```bash
# Start Redis
redis-server

# Launch the Gradio UI
python -m mirage.app
```

Then open [http://localhost:7860](http://localhost:7860) in your browser.

---

## Configuration

All pipeline settings live in `configs/`. Key options:

```yaml
# configs/pipeline.yaml
model: stabilityai/stable-diffusion-2-1
batch_size: 4
fp16: true
compile: true
interpolation_factor: 4   # frames between keyframes
output_resolution: [1280, 720]
```

---

## Project Structure

```
mirage/
├── configs/          # Pipeline and model configuration
├── docs/             # Documentation and diagrams
├── mirage/           # Core pipeline source code
│   ├── planner.py    # LLM scene planning
│   ├── generator.py  # SD keyframe generation
│   ├── interpolator.py # RIFE frame interpolation
│   ├── assembler.py  # FFmpeg video assembly
│   └── app.py        # Gradio UI + Redis queue
├── scripts/          # Benchmarking and utility scripts
├── tests/            # Unit and integration tests
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

---

## Tech Stack

| Component | Technology |
|:--|:--|
| Image generation | Stable Diffusion (diffusers) |
| Frame interpolation | RIFE |
| GPU acceleration | CUDA, FP16, torch.compile |
| Video assembly | FFmpeg |
| UI | Gradio |
| Job queue | Redis |
| Containerization | Docker |

---

## License

MIT — see [LICENSE](LICENSE) for details.

---

<div align="center">
  <a href="https://github.com/shivareddy42">github.com/shivareddy42</a>
</div>
