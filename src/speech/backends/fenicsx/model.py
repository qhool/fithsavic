from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import wave

from src.logging_utils import get_logger


logger = get_logger(__name__)
DEFAULT_FENICSX_MODEL_KEY = "default"


def _stable_seed(*parts: str) -> int:
    seed = 2166136261
    for part in parts:
        for byte in part.encode("utf-8"):
            seed ^= byte
            seed = (seed * 16777619) & 0xFFFFFFFF
    return seed


def _audio_sample_times(duration: float, sample_rate: int) -> tuple[float, ...]:
    if sample_rate <= 0:
        logger.error("Requested audio sample times with invalid sample_rate=%s", sample_rate)
        raise ValueError("sample_rate must be positive")
    frame_count = max(1, int(round(duration * sample_rate)))
    logger.debug("Generated %d audio sample times for duration=%s", frame_count, duration)
    return tuple(index / sample_rate for index in range(frame_count))


def _read_wav_samples(wav_path: Path) -> tuple[float, ...]:
    logger.debug("Reading worker WAV output from %s", wav_path)
    with wave.open(str(wav_path), "rb") as handle:
        frame_count = handle.getnframes()
        raw_frames = handle.readframes(frame_count)
        sample_width = handle.getsampwidth()
        if sample_width != 2:
            logger.error("Unexpected WAV sample width=%d path=%s", sample_width, wav_path)
            raise ValueError(f"expected 16-bit PCM output, got sample width {sample_width}")
    return tuple(
        int.from_bytes(raw_frames[index:index + 2], byteorder="little", signed=True) / 32767.0
        for index in range(0, len(raw_frames), 2)
    )


def _series_summary(values: tuple[float, ...] | list[float]) -> str:
    if not values:
        return "empty"
    return (
        f"n={len(values)} "
        f"min={min(values):.6g} "
        f"max={max(values):.6g} "
        f"first={values[0]:.6g} "
        f"last={values[-1]:.6g}"
    )


@dataclass(frozen=True)
class FenicsxAcousticSettings:
    tract_length_m: float = 0.03
    num_cells: int = 48
    wave_speed_m_per_s: float = 340.0
    base_damping: float = 20.0
    aperture_damping_scale: float = 18.0
    constriction_damping_scale: float = 14.0
    source_position_ratio: float = 0.08
    readout_position_ratio: float = 0.94
    source_gain: float = 18.0

    def to_payload(self) -> dict[str, float | int]:
        return {
            "tract_length_m": self.tract_length_m,
            "num_cells": self.num_cells,
            "wave_speed_m_per_s": self.wave_speed_m_per_s,
            "base_damping": self.base_damping,
            "aperture_damping_scale": self.aperture_damping_scale,
            "constriction_damping_scale": self.constriction_damping_scale,
            "source_position_ratio": self.source_position_ratio,
            "readout_position_ratio": self.readout_position_ratio,
            "source_gain": self.source_gain,
        }


@dataclass(frozen=True)
class FenicsxModelWiring:
    model_key: str = DEFAULT_FENICSX_MODEL_KEY
    speaker_profile_adapter: str = "default"
    tone_source: str = "default"
    noise_source: str = "default"
    clack_source: str = "default"
    breath_source: str = "default"
    excitation_mixer: str = "default"
    tract_model: str = "default"
    pressure_solver: str = "default"
    audio_postprocessor: str = "default"

    def to_payload(self) -> dict[str, str]:
        return {
            "model_key": self.model_key,
            "speaker_profile_adapter": self.speaker_profile_adapter,
            "tone_source": self.tone_source,
            "noise_source": self.noise_source,
            "clack_source": self.clack_source,
            "breath_source": self.breath_source,
            "excitation_mixer": self.excitation_mixer,
            "tract_model": self.tract_model,
            "pressure_solver": self.pressure_solver,
            "audio_postprocessor": self.audio_postprocessor,
        }


def default_fenicsx_model_wiring() -> FenicsxModelWiring:
    return FenicsxModelWiring()
