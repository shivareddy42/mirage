"""
Audio layer for video assembly.

Maps audio cue tags from the shot plan to ambient sound clips,
handles crossfading between shots, and mixes the final audio track.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

# Built-in audio cue mappings
# In production, these point to bundled .wav files
AUDIO_CUE_LIBRARY: dict[str, str] = {
    "wind": "assets/audio/wind_ambient.wav",
    "rain": "assets/audio/rain_light.wav",
    "rain_heavy": "assets/audio/rain_heavy.wav",
    "ocean": "assets/audio/ocean_waves.wav",
    "forest": "assets/audio/forest_birds.wav",
    "city": "assets/audio/city_traffic.wav",
    "crowd": "assets/audio/crowd_murmur.wav",
    "footsteps": "assets/audio/footsteps_gravel.wav",
    "silence": "assets/audio/silence.wav",
    "music_swell": "assets/audio/music_swell_cinematic.wav",
    "thunder": "assets/audio/thunder_distant.wav",
    "fire": "assets/audio/fire_crackling.wav",
}


class AudioMixer:
    """Manages audio track assembly for generated videos.

    Maps shot-level audio cues to sound files, trims to shot duration,
    applies crossfades at transitions, and produces a mixed audio track.

    Args:
        asset_dir: Base directory for audio assets.
        crossfade_sec: Duration of audio crossfade between shots.
        output_dir: Directory for intermediate and final audio files.
    """

    def __init__(
        self,
        asset_dir: str = "./assets/audio",
        crossfade_sec: float = 0.5,
        output_dir: str = "./output/audio",
    ) -> None:
        self.asset_dir = Path(asset_dir)
        self.crossfade_sec = crossfade_sec
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def resolve_cue(self, cue: Optional[str]) -> Optional[Path]:
        """Resolve an audio cue tag to a file path.

        Args:
            cue: Audio cue string (e.g., "wind", "footsteps").

        Returns:
            Path to audio file, or None if not found.
        """
        if not cue:
            return None

        cue_lower = cue.lower().strip()

        if cue_lower in AUDIO_CUE_LIBRARY:
            path = self.asset_dir / Path(AUDIO_CUE_LIBRARY[cue_lower]).name
            if path.exists():
                return path

        # Try direct file match
        direct = self.asset_dir / f"{cue_lower}.wav"
        if direct.exists():
            return direct

        logger.warning("Audio cue not found: '%s'", cue)
        return None

    def build_audio_track(
        self,
        shots: list[dict],
        output_path: str | Path,
    ) -> Optional[Path]:
        """Build a mixed audio track from shot audio cues.

        Uses FFmpeg to trim, crossfade, and concatenate audio clips
        matching each shot's duration and audio cue.

        Args:
            shots: List of dicts with 'audio_cue' and 'duration_sec' keys.
            output_path: Path for the final mixed audio file.

        Returns:
            Path to mixed audio file, or None if no audio cues exist.
        """
        output_path = Path(output_path)
        segments: list[dict] = []

        for i, shot in enumerate(shots):
            audio_path = self.resolve_cue(shot.get("audio_cue"))
            if audio_path is None:
                continue

            segments.append(
                {
                    "path": str(audio_path),
                    "duration_sec": shot["duration_sec"],
                    "index": i,
                }
            )

        if not segments:
            logger.info("No audio cues to mix")
            return None

        # Build FFmpeg filter graph for concatenation with crossfades
        filter_parts = []
        inputs = []

        for i, seg in enumerate(segments):
            inputs.extend(["-i", seg["path"]])
            # Trim each input to shot duration
            filter_parts.append(
                f"[{i}:a]atrim=0:{seg['duration_sec']},"
                f"afade=t=in:st=0:d=0.3,"
                f"afade=t=out:st={seg['duration_sec'] - 0.3}:d=0.3[a{i}]"
            )

        # Concatenate all segments
        concat_inputs = "".join(f"[a{i}]" for i in range(len(segments)))
        filter_parts.append(
            f"{concat_inputs}concat=n={len(segments)}:v=0:a=1[mixed]"
        )

        filter_graph = ";".join(filter_parts)

        cmd = [
            "ffmpeg",
            "-y",
            *inputs,
            "-filter_complex",
            filter_graph,
            "-map",
            "[mixed]",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            str(output_path),
        ]

        logger.info("Mixing %d audio segments", len(segments))
        try:
            subprocess.run(cmd, check=True, capture_output=True, timeout=60)
            logger.info("Audio track saved: %s", output_path)
            return output_path
        except subprocess.CalledProcessError as e:
            logger.error("FFmpeg audio mix failed: %s", e.stderr.decode()[:500])
            return None
        except FileNotFoundError:
            logger.error("FFmpeg not found — audio mixing disabled")
            return None
