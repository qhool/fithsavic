from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from src.logging_utils import get_logger


logger = get_logger(__name__)


@dataclass
class AudioRenderOptions:
    sample_rate: int = 44100
    mp3_quality: int = 2


def render_wav_to_mp3(wav_path: str | Path, mp3_path: str | Path, options: AudioRenderOptions) -> Path:
    wav_path = Path(wav_path)
    mp3_path = Path(mp3_path)
    mp3_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Rendering WAV to MP3 wav=%s mp3=%s quality=%d", wav_path, mp3_path, options.mp3_quality)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(wav_path),
            "-codec:a",
            "libmp3lame",
            "-q:a",
            str(options.mp3_quality),
            str(mp3_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    logger.debug("Rendered MP3 path=%s", mp3_path)
    return mp3_path
