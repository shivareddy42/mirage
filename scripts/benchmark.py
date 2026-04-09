"""
Performance benchmarking suite for Mirage.

Measures end-to-end and per-stage latency, GPU memory usage,
and throughput across different configurations. Outputs a
formatted comparison table.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    """Results from a single benchmark run."""

    config_name: str
    prompt: str
    total_time_sec: float = 0.0
    planning_time_sec: float = 0.0
    generation_time_sec: float = 0.0
    interpolation_time_sec: float = 0.0
    assembly_time_sec: float = 0.0
    peak_gpu_memory_mb: float = 0.0
    output_frames: int = 0
    output_duration_sec: float = 0.0
    output_file_size_mb: float = 0.0

    @property
    def generation_fps(self) -> float:
        if self.generation_time_sec == 0:
            return 0.0
        return self.output_frames / self.total_time_sec

    def to_row(self) -> list[str]:
        return [
            self.config_name,
            f"{self.total_time_sec:.1f}s",
            f"{self.planning_time_sec:.1f}s",
            f"{self.generation_time_sec:.1f}s",
            f"{self.interpolation_time_sec:.1f}s",
            f"{self.assembly_time_sec:.1f}s",
            f"{self.peak_gpu_memory_mb:.0f} MB",
            f"{self.generation_fps:.1f}",
        ]


def run_benchmark(
    prompt: str,
    config_path: str | None = None,
    config_name: str = "default",
) -> BenchmarkResult:
    """Run a single benchmark with timing instrumentation.

    Args:
        prompt: Text prompt to generate.
        config_path: Path to config YAML.
        config_name: Display name for this config.

    Returns:
        BenchmarkResult with per-stage timings.
    """
    from mirage.pipeline import MiragePipeline
    from mirage.utils.device import get_gpu_memory_info

    result = BenchmarkResult(config_name=config_name, prompt=prompt)
    pipeline = MiragePipeline.from_config(config_path)

    stage_times: dict[str, float] = {}
    last_time = time.perf_counter()

    def progress_callback(stage: str, progress: float) -> None:
        nonlocal last_time
        now = time.perf_counter()
        if stage not in stage_times:
            stage_times[stage] = 0.0
        stage_times[stage] = now - last_time
        last_time = now

    t0 = time.perf_counter()
    video_result = pipeline.generate(
        prompt=prompt,
        progress_callback=progress_callback,
    )
    result.total_time_sec = time.perf_counter() - t0

    # Map stage times
    result.planning_time_sec = stage_times.get("planning", 0.0)
    result.generation_time_sec = stage_times.get("generating", 0.0)
    result.interpolation_time_sec = stage_times.get("interpolating", 0.0)
    result.assembly_time_sec = stage_times.get("assembling", 0.0)

    # GPU memory
    mem = get_gpu_memory_info()
    result.peak_gpu_memory_mb = mem.get("allocated", 0.0)

    # Output stats
    result.output_duration_sec = video_result.duration_sec
    result.output_file_size_mb = video_result.file_size_mb

    return result


def print_results(results: list[BenchmarkResult]) -> None:
    """Print benchmark results as a formatted table."""
    headers = [
        "Config",
        "Total",
        "Planning",
        "Generation",
        "Interpolation",
        "Assembly",
        "Peak GPU",
        "FPS",
    ]

    rows = [r.to_row() for r in results]
    col_widths = [
        max(len(h), max(len(r[i]) for r in rows))
        for i, h in enumerate(headers)
    ]

    # Header
    header_line = " │ ".join(h.ljust(w) for h, w in zip(headers, col_widths))
    separator = "─┼─".join("─" * w for w in col_widths)

    print(f"\n{'Mirage Benchmark Results':^{sum(col_widths) + 3 * (len(headers) - 1)}}")
    print("=" * (sum(col_widths) + 3 * (len(headers) - 1)))
    print(header_line)
    print(separator)
    for row in rows:
        print(" │ ".join(v.ljust(w) for v, w in zip(row, col_widths)))
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Mirage Performance Benchmark")
    parser.add_argument(
        "--prompt",
        default="A samurai walks through a cherry blossom forest at sunset",
        help="Benchmark prompt",
    )
    parser.add_argument(
        "--configs",
        nargs="+",
        default=["configs/default.yaml", "configs/fast.yaml"],
        help="Config files to benchmark",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Save results as JSON to this path",
    )
    args = parser.parse_args()

    results = []
    for config_path in args.configs:
        name = Path(config_path).stem
        logger.info("Benchmarking config: %s", name)
        result = run_benchmark(args.prompt, config_path, name)
        results.append(result)

    print_results(results)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(
                [
                    {
                        "config": r.config_name,
                        "total_sec": r.total_time_sec,
                        "planning_sec": r.planning_time_sec,
                        "generation_sec": r.generation_time_sec,
                        "interpolation_sec": r.interpolation_time_sec,
                        "assembly_sec": r.assembly_time_sec,
                        "peak_gpu_mb": r.peak_gpu_memory_mb,
                    }
                    for r in results
                ],
                f,
                indent=2,
            )
        logger.info("Results saved: %s", args.output)


if __name__ == "__main__":
    main()
