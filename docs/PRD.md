# Mirage — AI Video Generation Pipeline
## Product Requirements Document v1.0

---

## 1. Overview

**Mirage** is an end-to-end AI video generation system that transforms natural language prompts into short, temporally coherent video clips. The pipeline chains an LLM-based scene planner, a Stable Diffusion keyframe generator, a frame interpolation engine, and a video assembler — all behind a Gradio interface with Redis-backed job queuing and WebSocket progress streaming.

**Repository**: `github.com/shivareddy42/mirage`

---

## 2. Problem Statement

Existing text-to-video tools either produce single-shot clips with no narrative structure, or require users to manually specify every visual parameter. There's no open-source pipeline that:

1. Decomposes a text prompt into a **structured shot sequence** (camera angles, transitions, pacing)
2. Generates **visually consistent keyframes** per shot using diffusion models
3. Interpolates between keyframes for **temporal coherence** (no flickering/jitter)
4. Assembles everything into a polished clip with **transitions and audio cues**
5. Does all of this with **optimized inference** (batched CUDA streams, FP16) at interactive speeds

Mirage closes this gap.

---

## 3. Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     GRADIO UI                           │
│  prompt input → progress bar (WebSocket) → video player │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────┐
│                  JOB QUEUE (Redis)                        │
│  enqueue → worker pool → status updates → result store   │
└──────────────────────┬───────────────────────────────────┘
                       │
          ┌────────────┼────────────┐
          ▼            ▼            ▼
   ┌────────────┐ ┌─────────┐ ┌──────────┐
   │   SCENE    │ │KEYFRAME │ │  FRAME   │
   │  PLANNER   │→│GENERATOR│→│INTERPOLAT│
   │  (LLM)     │ │  (SD)   │ │  (RIFE)  │
   └────────────┘ └─────────┘ └──────────┘
                                    │
                                    ▼
                          ┌──────────────────┐
                          │  VIDEO ASSEMBLER  │
                          │ (FFmpeg + audio)  │
                          └──────────────────┘
```

### 3.1 Scene Planner (`mirage/planner/`)

**Input**: Raw text prompt (e.g., "A samurai walks through a cherry blossom forest at sunset")

**Output**: Structured `ShotPlan` — a sequence of shots, each with:
- `description`: refined visual prompt for Stable Diffusion
- `camera`: angle/movement (wide, close-up, tracking, static)
- `duration_sec`: target duration for the shot
- `transition`: how this shot connects to the next (cut, dissolve, fade)
- `audio_cue`: ambient sound tag (wind, footsteps, music swell)
- `style_modifiers`: additional SD prompt tokens (lighting, color grade)

**Implementation**:
- Uses OpenAI-compatible API (supports local models via vLLM/Ollama)
- System prompt encodes cinematography heuristics (rule of thirds, 180-degree rule, shot variety)
- Structured JSON output with Pydantic validation
- Fallback: if LLM output fails validation, retry with tighter constraints (max 3 retries)

### 3.2 Keyframe Generator (`mirage/diffusion/`)

**Input**: `ShotPlan` with per-shot visual prompts

**Output**: Set of keyframes (PIL Images) per shot — typically 2-4 keyframes depending on shot duration

**Implementation**:
- Stable Diffusion 2.1 via `diffusers` library
- **Style consistency**: shared prompt prefix + per-shot LoRA conditioning (optional)
- **Seed management**: deterministic seeds per shot for reproducibility; configurable variance between keyframes within a shot
- **Batch optimization**:
  - Groups keyframes across shots into CUDA stream batches
  - FP16 (`torch.float16`) execution on GPU, FP32 fallback on CPU
  - `torch.cuda.Stream` for overlapping compute and memory transfers
  - Configurable batch size (default: 4 keyframes/batch)
- **Negative prompts**: default set for quality (no blur, no artifacts, no watermarks)

### 3.3 Frame Interpolation (`mirage/interpolation/`)

**Input**: Ordered keyframes per shot + target FPS

**Output**: Dense frame sequences with smooth temporal transitions

**Implementation**:
- RIFE (Real-Time Intermediate Flow Estimation) v4.6 for frame interpolation
- Recursive interpolation: generates 2^n intermediate frames between each keyframe pair
- Optical flow warping for temporal coherence
- Post-processing: temporal smoothing filter to reduce residual flicker
- Configurable output FPS (default: 24)

### 3.4 Video Assembler (`mirage/video/`)

**Input**: Dense frame sequences per shot + transition specs + audio cues

**Output**: Final `.mp4` file

**Implementation**:
- FFmpeg subprocess for video encoding (H.264, CRF 18)
- Transition rendering:
  - `cut`: direct concatenation
  - `dissolve`: alpha-blended crossfade over N frames
  - `fade`: fade-to-black between shots
- Audio layer:
  - Maps `audio_cue` tags to bundled ambient sound clips
  - Crossfades audio between shots
  - Optional: generated ambient audio via AudioCraft (stretch goal)
- Resolution: 512x512 default (matches SD output), configurable up to 1024x1024

### 3.5 API & Interface (`mirage/api/`)

**Gradio App**:
- Text input → Generate button → Progress → Video player
- Advanced settings panel: model selection, FPS, resolution, seed, style preset
- Gallery of recent generations

**Job Queue**:
- Redis-backed (RQ or Celery) for async job processing
- Worker pool (configurable concurrency, default: 2 workers)
- Job states: `queued` → `planning` → `generating` → `interpolating` → `assembling` → `complete` / `failed`
- WebSocket progress streaming: real-time stage updates + percentage within each stage

**REST API** (optional):
- `POST /generate` — submit prompt, returns job ID
- `GET /status/{job_id}` — poll job status
- `GET /result/{job_id}` — download completed video

---

## 4. Performance Targets

| Metric | Baseline (naive) | Optimized (Mirage) | Speedup |
|--------|-------------------|---------------------|---------|
| End-to-end generation (10s clip) | ~340s | ~47s | **7.2x** |
| Keyframe generation (8 frames) | ~240s | ~28s | 8.6x |
| Frame interpolation (192 frames) | ~80s | ~12s | 6.7x |
| Video assembly | ~20s | ~7s | 2.9x |

**Optimization techniques**:
1. Batched CUDA streams — overlap compute across keyframe batches
2. FP16 execution — halves memory bandwidth, enables larger batches
3. Compiled UNet (`torch.compile` with `reduce-overhead` mode)
4. Precomputed text embeddings — encode prompts once, reuse across keyframes
5. Memory-efficient attention (xformers) for SD UNet
6. Parallel FFmpeg encoding while interpolation continues

---

## 5. Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| Diffusion | `diffusers`, Stable Diffusion 2.1 |
| LLM | OpenAI-compatible API (GPT-4 / local via vLLM) |
| Interpolation | RIFE v4.6 (PyTorch) |
| Video | FFmpeg (subprocess) |
| UI | Gradio 4.x |
| Queue | Redis + RQ |
| Progress | WebSocket (via Gradio) |
| Validation | Pydantic v2 |
| Testing | pytest + pytest-asyncio |
| Config | YAML + dataclasses |
| Containerization | Docker + docker-compose |

---

## 6. Directory Structure

```
mirage/
├── mirage/
│   ├── __init__.py
│   ├── pipeline.py              # Main orchestrator
│   ├── planner/
│   │   ├── __init__.py
│   │   ├── scene_planner.py     # LLM-based shot decomposition
│   │   ├── prompts.py           # System prompts & templates
│   │   └── models.py            # Pydantic schemas (ShotPlan, Shot, etc.)
│   ├── diffusion/
│   │   ├── __init__.py
│   │   ├── generator.py         # SD keyframe generation
│   │   ├── optimizer.py         # CUDA streams, FP16, torch.compile
│   │   └── presets.py           # Style presets & negative prompts
│   ├── interpolation/
│   │   ├── __init__.py
│   │   ├── interpolator.py      # RIFE frame interpolation
│   │   └── temporal.py          # Temporal smoothing & post-processing
│   ├── video/
│   │   ├── __init__.py
│   │   ├── assembler.py         # FFmpeg video assembly
│   │   ├── transitions.py       # Cut/dissolve/fade rendering
│   │   └── audio.py             # Audio cue mapping & mixing
│   ├── api/
│   │   ├── __init__.py
│   │   ├── app.py               # Gradio application
│   │   ├── worker.py            # Redis job worker
│   │   └── progress.py          # WebSocket progress streaming
│   └── utils/
│       ├── __init__.py
│       ├── config.py            # YAML config loader
│       ├── logging.py           # Structured logging
│       └── device.py            # GPU/CPU detection & management
├── configs/
│   ├── default.yaml             # Default configuration
│   └── fast.yaml                # Speed-optimized config (lower quality)
├── tests/
│   ├── test_planner.py
│   ├── test_generator.py
│   ├── test_interpolator.py
│   ├── test_assembler.py
│   └── test_pipeline.py
├── scripts/
│   ├── benchmark.py             # Performance benchmarking
│   └── download_models.py       # Model weight downloader
├── docs/
│   ├── PRD.md                   # This document
│   └── ARCHITECTURE.md          # Detailed architecture notes
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── README.md
└── LICENSE
```

---

## 7. Configuration

All runtime parameters are configurable via YAML:

```yaml
planner:
  model: "gpt-4"
  api_base: "https://api.openai.com/v1"
  max_retries: 3
  max_shots: 6

diffusion:
  model_id: "stabilityai/stable-diffusion-2-1"
  batch_size: 4
  num_inference_steps: 30
  guidance_scale: 7.5
  fp16: true
  compile_unet: true
  xformers: true

interpolation:
  model: "rife-v4.6"
  target_fps: 24
  recursive_passes: 3    # 2^3 = 8 intermediate frames per pair
  temporal_smooth: true

video:
  codec: "libx264"
  crf: 18
  resolution: [512, 512]
  audio_enabled: true

api:
  redis_url: "redis://localhost:6379"
  max_workers: 2
  max_concurrent_jobs: 4
  websocket_enabled: true
```

---

## 8. User Flow

1. User opens Gradio app → enters prompt: "A samurai walks through a cherry blossom forest at sunset"
2. App enqueues job in Redis → returns job ID → UI shows progress bar
3. **Scene Planner** decomposes into shots:
   - Shot 1: Wide establishing — forest canopy, petals falling, golden light (3s)
   - Shot 2: Medium tracking — samurai walking, armor detail (3s)
   - Shot 3: Close-up — samurai's face, petals on shoulder (2s)
   - Shot 4: Wide pull-back — samurai receding into forest, sun dipping (2s)
4. **Keyframe Generator** produces 2-3 keyframes per shot (10 total) via batched SD inference
5. **Frame Interpolator** fills 24fps between keyframes → 240 frames total
6. **Video Assembler** applies transitions, mixes audio → outputs 10s MP4
7. UI receives completion event → plays video inline

---

## 9. Milestones

| Phase | Scope | Status |
|-------|-------|--------|
| **P0** | Core pipeline: planner → generator → interpolator → assembler | 🔨 Building |
| **P1** | Gradio UI + Redis queue + WebSocket progress | Planned |
| **P2** | CUDA stream batching + FP16 + torch.compile optimizations | Planned |
| **P3** | Docker packaging + benchmark suite | Planned |
| **P4** | Audio layer + style presets + LoRA conditioning | Stretch |

---

## 10. Success Criteria

- [ ] Single prompt → coherent multi-shot video in under 60s on A100
- [ ] 7.2x speedup vs naive sequential execution (benchmarked)
- [ ] Gradio UI with real-time progress streaming
- [ ] Fully containerized with `docker-compose up`
- [ ] Comprehensive test suite with >80% coverage on core modules
- [ ] Clean README with architecture diagram, demo GIF, and quickstart
