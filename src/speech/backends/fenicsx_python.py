from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import tomllib
import wave

from src.core.speech_models import Speaker, VocalMotor, VocalMotorChunk
from src.speech.backends.base import (
    CHANNEL_NAMES,
    ChunkAudioRenderResult,
    ChunkRenderResult,
    ClackRenderEvent,
    SpeechBackend,
    evaluate_chunk_channels,
    uniform_sample_times,
)


def _stable_seed(*parts: str) -> int:
    seed = 2166136261
    for part in parts:
        for byte in part.encode("utf-8"):
            seed ^= byte
            seed = (seed * 16777619) & 0xFFFFFFFF
    return seed


def _audio_sample_times(duration: float, sample_rate: int) -> tuple[float, ...]:
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    frame_count = max(1, int(round(duration * sample_rate)))
    return tuple(index / sample_rate for index in range(frame_count))


def _read_wav_samples(wav_path: Path) -> tuple[float, ...]:
    with wave.open(str(wav_path), "rb") as handle:
        frame_count = handle.getnframes()
        raw_frames = handle.readframes(frame_count)
        sample_width = handle.getsampwidth()
        if sample_width != 2:
            raise ValueError(f"expected 16-bit PCM output, got sample width {sample_width}")
    return tuple(
        int.from_bytes(raw_frames[index:index + 2], byteorder="little", signed=True) / 32767.0
        for index in range(0, len(raw_frames), 2)
    )


@dataclass(frozen=True)
class FenicsxPythonDriverTables:
    source_terms: dict[str, tuple[float, ...]]
    tract_controls: dict[str, tuple[float, ...]]
    clack_events: tuple[ClackRenderEvent, ...]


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


class FenicsxPythonBackend(SpeechBackend):
    name = "fenicsx-python"

    def __init__(
        self,
        *,
        time_step: float = 1.0 / 1000.0,
        python_executable: str | Path | None = None,
        acoustic_settings: FenicsxAcousticSettings | None = None,
    ) -> None:
        super().__init__(time_step=time_step)
        self._python_executable = Path(python_executable) if python_executable is not None else None
        self.acoustic_settings = acoustic_settings or FenicsxAcousticSettings()

    @property
    def fenicsx_available(self) -> bool:
        return importlib.util.find_spec("dolfinx") is not None

    @property
    def repo_root(self) -> Path:
        return Path(__file__).resolve().parents[3]

    @property
    def worker_script_path(self) -> Path:
        return Path(__file__).with_name("_fenicsx_worker.py")

    @property
    def local_config_path(self) -> Path:
        return self.repo_root / "fithsavic.local.toml"

    def resolve_python_executable(self) -> Path:
        if self._python_executable is not None:
            return self._python_executable

        env_python = os.environ.get("FITHSAVIC_FENICSX_PYTHON")
        if env_python:
            return Path(env_python)

        if self.local_config_path.exists():
            payload = tomllib.loads(self.local_config_path.read_text(encoding="utf-8"))
            conda = payload.get("conda", {})
            miniforge_path = conda.get("miniforge_path")
            env_name = conda.get("env_name")
            if isinstance(miniforge_path, str) and isinstance(env_name, str):
                candidate = Path(miniforge_path) / "envs" / env_name / "bin" / "python"
                if candidate.exists():
                    return candidate

        if self.fenicsx_available:
            return Path(sys.executable)

        raise FileNotFoundError(
            "unable to resolve a FEniCSx Python interpreter; set FITHSAVIC_FENICSX_PYTHON "
            "or configure fithsavic.local.toml"
        )

    def _speaker_schema(self, vocal_motor: VocalMotor, speaker_id: str) -> dict[str, object] | None:
        if vocal_motor.speakers is None or not isinstance(vocal_motor.speakers, dict):
            return None
        speaker = vocal_motor.speakers.get(speaker_id)
        if not isinstance(speaker, Speaker):
            return None
        return speaker.to_schema().model_dump(mode="json", by_alias=True, exclude_none=True)

    def render_chunk(
        self,
        vocal_motor: VocalMotor,
        chunk: VocalMotorChunk,
        *,
        sample_times: tuple[float, ...] | None = None,
    ) -> ChunkRenderResult:
        local_times = sample_times or uniform_sample_times(chunk.duration, self.time_step)
        channels = evaluate_chunk_channels(vocal_motor, chunk, local_times)
        clacks = tuple(
            ClackRenderEvent(
                speaker_id=chunk.speaker,
                chunk_id=chunk.id,
                absolute_t=chunk.start + clack.t,
                local_t=clack.t,
                closure_drive=clack.closure_drive,
            )
            for clack in chunk.channels.jaw.clacks
        )

        driver_tables = FenicsxPythonDriverTables(
            source_terms={
                channel_name: channels[channel_name]
                for channel_name in (
                    "respiration.air_sac_pressure_drive",
                    "respiration.expiratory_drive",
                    "respiration.inspiratory_brake",
                    "syrinx_left.labial_tension",
                    "syrinx_left.medial_adduction",
                    "syrinx_left.lateral_abduction",
                    "syrinx_right.labial_tension",
                    "syrinx_right.medial_adduction",
                    "syrinx_right.lateral_abduction",
                )
            },
            tract_controls={
                channel_name: channels[channel_name]
                for channel_name in CHANNEL_NAMES
                if channel_name.startswith("upper_tract.")
                or channel_name.startswith("tongue.")
                or channel_name.startswith("jaw.")
            },
            clack_events=clacks,
        )

        python_executable: str | None
        try:
            python_executable = str(self.resolve_python_executable())
        except FileNotFoundError:
            python_executable = None

        return ChunkRenderResult(
            backend_name=self.name,
            speaker_id=chunk.speaker,
            chunk_id=chunk.id,
            start=chunk.start,
            duration=chunk.duration,
            time_step=self.time_step,
            sample_times=local_times,
            channels=channels,
            clacks=clacks,
            extra={
                "driver_tables": driver_tables,
                "fenicsx_available": self.fenicsx_available,
                "worker_python": python_executable,
            },
        )

    def render_chunk_audio(
        self,
        vocal_motor: VocalMotor,
        chunk: VocalMotorChunk,
        *,
        sample_rate: int = 16000,
        output_wav_path: str | Path | None = None,
    ) -> ChunkAudioRenderResult:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")

        sample_times = _audio_sample_times(chunk.duration, sample_rate)
        channels = evaluate_chunk_channels(vocal_motor, chunk, sample_times)
        clacks = tuple(
            ClackRenderEvent(
                speaker_id=chunk.speaker,
                chunk_id=chunk.id,
                absolute_t=chunk.start + clack.t,
                local_t=clack.t,
                closure_drive=clack.closure_drive,
            )
            for clack in chunk.channels.jaw.clacks
        )
        payload = {
            "speaker_id": chunk.speaker,
            "chunk_id": chunk.id,
            "sample_rate": sample_rate,
            "seed": _stable_seed(chunk.speaker, chunk.id, str(sample_rate)),
            "speaker": self._speaker_schema(vocal_motor, chunk.speaker),
            "settings": self.acoustic_settings.to_payload(),
            "channels": {channel_name: list(series) for channel_name, series in channels.items()},
            "clacks": [
                {
                    "absolute_t": clack.absolute_t,
                    "local_t": clack.local_t,
                    "closure_drive": clack.closure_drive,
                }
                for clack in clacks
            ],
        }

        python_executable = self.resolve_python_executable()
        diagnostics: dict[str, object]
        with tempfile.TemporaryDirectory(prefix=f"fithsavic-fenicsx-{chunk.id}-") as tmp_dir:
            tmp_path = Path(tmp_dir)
            input_path = tmp_path / "chunk.json"
            wav_path = Path(output_wav_path) if output_wav_path is not None else tmp_path / "chunk.wav"
            diagnostics_path = tmp_path / "diagnostics.json"
            input_path.write_text(json.dumps(payload), encoding="utf-8")
            result = subprocess.run(
                [
                    str(python_executable),
                    str(self.worker_script_path),
                    str(input_path),
                    str(wav_path),
                    str(diagnostics_path),
                ],
                cwd=self.repo_root,
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                raise RuntimeError(
                    "fenicsx worker failed with exit code "
                    f"{result.returncode}: {result.stderr.strip() or result.stdout.strip()}"
                )
            diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
            samples = _read_wav_samples(wav_path)

        return ChunkAudioRenderResult(
            backend_name=self.name,
            speaker_id=chunk.speaker,
            chunk_id=chunk.id,
            start=chunk.start,
            duration=chunk.duration,
            sample_rate=sample_rate,
            samples=samples,
            clacks=clacks,
            wav_path=Path(output_wav_path) if output_wav_path is not None else None,
            extra={
                "diagnostics": diagnostics,
                "worker_python": str(python_executable),
                "worker_script": str(self.worker_script_path),
            },
        )
