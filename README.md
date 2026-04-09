<h1 align="center">
  <br>
  <img src="docs/assets/mirage-logo.svg" alt="Mirage" width="120">
  <br>
  Mirage
  <br>
</h1>

<h4 align="center">AI Video Generation Pipeline — Text → Shots → Keyframes → Video</h4>

<p align="center">
  <a href="#performance"><img src="https://img.shields.io/badge/speedup-7.2x-brightgreen?style=flat-square" alt="Speedup"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.10+-blue?style=flat-square&logo=python" alt="Python"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.1+-ee4c2c?style=flat-square&logo=pytorch" alt="PyTorch"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="License"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> •
  <a href="#architecture">Architecture</a> •
  <a href="#performance">Performance</a> •
  <a href="#usage">Usage</a> •
  <a href="docs/PRD.md">PRD</a>
</p>

---

Mirage is an end-to-end video generation system that transforms natural language prompts into short, temporally coherent video clips. It chains an **LLM-based scene planner**, a **Stable Diffusion keyframe generator**, a **RIFE frame interpolation engine**, and an **FFmpeg video assembler** — all behind a Gradio interface with Redis-backed job queuing and WebSocket progress streaming.

<p align="center">
  <img src="docs/assets/demo.svg" alt="Mirage Demo" width="780">
</p>

## Quickstart

### Docker (recommended)

```bash
git clone https://github.com/shivareddy42/mirage.git
cd mirage

# Set your OpenAI API key (used for scene planning)
export OPENAI_API_KEY=sk-...

# Launch with GPU support
docker compose up --build
```

Open `http://localhost:7860` in your browser.

### Local install

```bash
# Requires Python 3.10+, CUDA 11.8+, FFmpeg
pip install -e ".[dev]"

# Download model weights
python scripts/download_models.py

# Run the pipeline
mirage "A samurai walks through a cherry blossom forest at sunset"

# Or launch the web UI
mirage-ui
```

## Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" alt="Mirage Architecture" width="820">
</p>

```
mirage/
├── mirage/
│   ├── pipeline.py              # Main orchestrator — chains all stages
│   ├── planner/
│   │   ├── scene_planner.py     # LLM-based shot decomposition
│   │   ├── prompts.py           # Cinematography-informed system prompts
│   │   └── models.py            # Pydantic schemas (ShotPlan, Shot, etc.)
│   ├── diffusion/
│   │   ├── generator.py         # SD keyframe generation with batched CUDA
│   │   ├── optimizer.py         # CUDA streams, FP16, torch.compile, xformers
│   │   └── presets.py           # Style presets & negative prompts
│   ├── interpolation/
│   │   ├── interpolator.py      # RIFE v4.6 frame interpolation
│   │   └── temporal.py          # Gaussian temporal smoothing
│   ├── video/
│   │   ├── assembler.py         # FFmpeg video encoding
│   │   ├── transitions.py       # Cut/dissolve/fade rendering
│   │   └── audio.py             # Audio cue mapping & mixing
│   ├── api/
│   │   ├── app.py               # Gradio web interface
│   │   ├── worker.py            # Redis RQ job worker
│   │   └── progress.py          # WebSocket progress streaming
│   └── utils/
│       ├── config.py            # YAML config loader
│       ├── device.py            # GPU/CPU detection
│       └── logging.py           # Structured logging
├── configs/
│   ├── default.yaml             # Production config
│   └── fast.yaml                # Speed-optimized (lower quality)
├── tests/                       # pytest suite
├── scripts/
│   ├── benchmark.py             # Performance benchmarking
│   └── download_models.py       # Model weight downloader
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

### Pipeline Stages

**1. Scene Planner** — An LLM (GPT-4 or local model via vLLM) decomposes a text prompt into a structured `ShotPlan`: a sequence of shots with camera angles, transitions, audio cues, and Stable Diffusion-optimized visual descriptions. The system prompt encodes cinematography heuristics (rule of thirds, 180-degree rule, shot variety). Output is Pydantic-validated JSON with automatic retry on schema failures.

**2. Keyframe Generator** — Stable Diffusion 2.1 generates 2-4 keyframes per shot. Key optimizations:
  - **Batched CUDA streams** — overlaps compute and memory transfers across keyframe batches
  - **FP16 execution** — halves memory bandwidth, enables larger batch sizes
  - **`torch.compile`** on UNet — kernel fusion via `reduce-overhead` mode
  - **Precomputed text embeddings** — encodes prompts once, reuses across keyframes per shot
  - **xformers** memory-efficient attention — reduces peak VRAM usage

**3. Frame Interpolator** — RIFE v4.6 generates dense frame sequences between sparse keyframes. Uses recursive interpolation (3 passes = 8x frame density) with optical flow estimation. Post-processing applies a Gaussian temporal filter to eliminate residual flicker between interpolation segments.

**4. Video Assembler** — FFmpeg encodes the frame sequence to H.264 (CRF 18) with shot transitions (cut, dissolve, fade-to-black, wipe) and audio mixing from per-shot ambient sound cues. Outputs MP4 with `faststart` flag for web streaming.

## Performance

Benchmarked on NVIDIA A100 (80GB) generating a 10-second, 24fps, 512×512 clip:

| Stage | Naive Sequential | Mirage Optimized | Speedup |
|-------|:----------------:|:----------------:|:-------:|
| Scene Planning | ~5s | ~5s | 1.0x |
| Keyframe Generation (8 frames) | ~240s | ~28s | **8.6x** |
| Frame Interpolation (192 frames) | ~80s | ~12s | **6.7x** |
| Video Assembly | ~20s | ~7s | **2.9x** |
| **End-to-end** | **~340s** | **~47s** | **7.2x** |

### What drives the speedup

| Optimization | Impact |
|-------------|--------|
| Batched CUDA streams | Overlaps compute across keyframe batches — eliminates pipeline bubbles |
| FP16 execution | 2x memory bandwidth reduction → larger batches fit in VRAM |
| `torch.compile` (UNet) | Kernel fusion + operator optimization via Triton |
| Precomputed embeddings | Eliminates redundant CLIP encoder passes per shot |
| xformers attention | O(n) memory vs O(n²) for self-attention |
| Parallel FFmpeg | Begins encoding while interpolation continues on remaining shots |

## Usage

### CLI

```bash
# Basic generation
mirage "A cyberpunk city at night with neon reflections in rain"

# With options
mirage "Hot air balloons over Cappadocia" \
  --duration 15 \
  --style cinematic \
  --config configs/fast.yaml \
  --verbose
```

### Python API

```python
from mirage.pipeline import MiragePipeline

pipeline = MiragePipeline.from_config("configs/default.yaml")

result = pipeline.generate(
    prompt="Underwater coral reef with tropical fish",
    target_duration_sec=10.0,
    style_preset="cinematic",
    progress_callback=lambda stage, pct: print(f"{stage}: {pct:.0%}"),
)

print(f"Video: {result.video_path} ({result.file_size_mb:.1f} MB)")
```

### Async (Redis Queue)

```bash
# Terminal 1: Start Redis
redis-server

# Terminal 2: Start worker(s)
mirage-worker

# Terminal 3: Launch UI
mirage-ui
```

### Style Presets

| Preset | Description |
|--------|-------------|
| `cinematic` | 35mm film, shallow DOF, anamorphic flare, color graded |
| `anime` | Studio Ghibli style, vivid colors, clean linework |
| `photorealistic` | DSLR photo, 8K UHD, natural lighting |
| `oil_painting` | Impasto brushstrokes, chiaroscuro lighting |
| `cyberpunk` | Neon lights, holographic ads, Blade Runner aesthetic |
| `watercolor` | Soft washes, visible paper texture, pastel palette |

## Configuration

All runtime parameters are configurable via YAML:

```yaml
# configs/default.yaml
planner:
  model: "gpt-4"                    # Any OpenAI-compatible model
  api_base: "https://api.openai.com/v1"
  max_shots: 6

diffusion:
  model_id: "stabilityai/stable-diffusion-2-1"
  batch_size: 4                      # Keyframes per CUDA batch
  num_inference_steps: 30
  guidance_scale: 7.5
  fp16: true
  compile_unet: true
  xformers: true

interpolation:
  target_fps: 24
  recursive_passes: 3                # 2^3 = 8x frame density
  temporal_smooth: true

video:
  codec: "libx264"
  crf: 18                            # Visually lossless
  resolution: [512, 512]
  audio_enabled: true
```

## Testing

```bash
pip install -e ".[dev]"
pytest tests/ -v --cov=mirage

# Skip GPU-dependent tests
pytest tests/ -v -m "not slow"
```

## Requirements

- Python 3.10+
- CUDA 11.8+ (for GPU acceleration)
- FFmpeg (for video encoding)
- Redis (optional, for async queue mode)
- 8GB+ VRAM recommended (A100/4090 for full speed)

## License

MIT — see [LICENSE](LICENSE) for details.

---

<p align="center">
  Built by <a href="https://shivareddy42.github.io">Shiva Reddy Peddireddy</a>
</p>
