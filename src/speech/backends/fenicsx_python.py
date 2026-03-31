from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import wave

from src.core.speech_models import Speaker, VocalMotor, VocalMotorChunk
from src.logging_utils import get_logger
from src.progress import ProgressCallback, emit_progress
from src.speech.backends.base import (
    CHANNEL_NAMES,
    ChunkAudioRenderResult,
    ClackRenderEvent,
    SpeakerAudioRenderResult,
    SpeechBackend,
    _select_speaker_window,
    _speaker_chunks,
    _write_wav,
    evaluate_chunk_channels,
)


logger = get_logger(__name__)
WORKER_PROGRESS_PREFIX = "PROGRESS"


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
        logger.info(
            "Initialized FEniCSx backend time_step=%s explicit_python=%s",
            self.time_step,
            self._python_executable,
        )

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

    def _worker_environment(self) -> dict[str, str]:
        env = dict(os.environ)
        repo_root = str(self.repo_root)
        existing_pythonpath = env.get("PYTHONPATH")
        if existing_pythonpath:
            env["PYTHONPATH"] = os.pathsep.join((repo_root, existing_pythonpath))
        else:
            env["PYTHONPATH"] = repo_root
        env.setdefault("UCX_TLS", "self")
        return env

    def resolve_python_executable(self) -> Path:
        if self._python_executable is not None:
            logger.debug("Using explicit FEniCSx python executable %s", self._python_executable)
            return self._python_executable

        env_python = os.environ.get("FITHSAVIC_FENICSX_PYTHON")
        if env_python:
            logger.info("Using FEniCSx python from env var %s", env_python)
            return Path(env_python)

        if self.local_config_path.exists():
            payload = tomllib.loads(self.local_config_path.read_text(encoding="utf-8"))
            conda = payload.get("conda", {})
            miniforge_path = conda.get("miniforge_path")
            env_name = conda.get("env_name")
            if isinstance(miniforge_path, str) and isinstance(env_name, str):
                candidate = Path(miniforge_path) / "envs" / env_name / "bin" / "python"
                if candidate.exists():
                    logger.info("Resolved FEniCSx python from local config path=%s", candidate)
                    return candidate
                logger.warning("Configured FEniCSx python does not exist at %s", candidate)

        if self.fenicsx_available:
            logger.warning("Falling back to current interpreter for FEniCSx backend: %s", sys.executable)
            return Path(sys.executable)

        logger.critical("Failed to resolve any FEniCSx Python interpreter")
        raise FileNotFoundError(
            "unable to resolve a FEniCSx Python interpreter; set FITHSAVIC_FENICSX_PYTHON "
            "or configure fithsavic.local.toml"
        )

    def _speaker_schema(self, vocal_motor: VocalMotor, speaker_id: str) -> dict[str, object] | None:
        if vocal_motor.speakers is None or not isinstance(vocal_motor.speakers, dict):
            logger.debug("No inline speaker schema available for speaker=%s", speaker_id)
            return None
        speaker = vocal_motor.speakers.get(speaker_id)
        if not isinstance(speaker, Speaker):
            logger.warning("Speaker metadata missing or unresolved for speaker=%s", speaker_id)
            return None
        schema = speaker.to_schema().model_dump(mode="json", by_alias=True, exclude_none=True)
        logger.debug("Serialized speaker metadata for speaker=%s keys=%s", speaker_id, sorted(schema.keys()))
        return schema

    def _render_chunk_audio(
        self,
        vocal_motor: VocalMotor,
        chunk: VocalMotorChunk,
        *,
        sample_rate: int = 16000,
        output_wav_path: str | Path | None = None,
    ) -> ChunkAudioRenderResult:
        if sample_rate <= 0:
            logger.error("Invalid audio sample rate=%s for chunk=%s", sample_rate, chunk.id)
            raise ValueError("sample_rate must be positive")

        logger.info(
            "Rendering FEniCSx chunk audio chunk=%s speaker=%s duration=%s sample_rate=%d",
            chunk.id,
            chunk.speaker,
            chunk.duration,
            sample_rate,
        )
        sample_times = _audio_sample_times(chunk.duration, sample_rate)
        logger.debug(
            "Generated audio-rate sample times for chunk=%s count=%d",
            chunk.id,
            len(sample_times),
        )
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
        logger.debug("Collected %d clack events for chunk=%s", len(clacks), chunk.id)
        for channel_name in CHANNEL_NAMES:
            logger.debug(
                "Chunk=%s sampled control channel=%s %s",
                chunk.id,
                channel_name,
                _series_summary(channels[channel_name]),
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
            "breaths": [
                {
                    "start": breath.start,
                    "duration": breath.duration,
                    "drive": breath.drive,
                    "nasal_fraction": breath.nasal_fraction,
                }
                for breath in chunk.breaths
            ],
        }
        logger.info(
            "Assembled FEniCSx control payload chunk=%s channels=%d clacks=%d breaths=%d",
            chunk.id,
            len(payload["channels"]),
            len(payload["clacks"]),
            len(payload["breaths"]),
        )
        logger.debug(
            "Payload settings for chunk=%s: %s",
            chunk.id,
            payload["settings"],
        )

        python_executable = self.resolve_python_executable()
        diagnostics: dict[str, object]
        with tempfile.TemporaryDirectory(prefix=f"fithsavic-fenicsx-{chunk.id}-") as tmp_dir:
            tmp_path = Path(tmp_dir)
            input_path = tmp_path / "chunk.json"
            wav_path = Path(output_wav_path) if output_wav_path is not None else tmp_path / "chunk.wav"
            diagnostics_path = tmp_path / "diagnostics.json"
            logger.debug("Writing FEniCSx worker payload to %s", input_path)
            input_path.write_text(json.dumps(payload), encoding="utf-8")
            logger.info("Launching FEniCSx worker chunk=%s python=%s", chunk.id, python_executable)
            result = subprocess.run(
                [
                    str(python_executable),
                    str(self.worker_script_path),
                    str(input_path),
                    str(wav_path),
                    str(diagnostics_path),
                ],
                cwd=self.repo_root,
                env=self._worker_environment(),
                capture_output=True,
                text=True,
            )
            if result.returncode != 0:
                logger.critical(
                    "FEniCSx worker failed chunk=%s returncode=%d stderr=%s",
                    chunk.id,
                    result.returncode,
                    result.stderr.strip() or result.stdout.strip(),
                )
                raise RuntimeError(
                    "fenicsx worker failed with exit code "
                    f"{result.returncode}: {result.stderr.strip() or result.stdout.strip()}"
                )
            logger.debug("Reading FEniCSx diagnostics from %s", diagnostics_path)
            diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
            logger.debug("Worker diagnostics chunk=%s metrics=%s", chunk.id, diagnostics.get("metrics", {}))
            samples = _read_wav_samples(wav_path)

        logger.info(
            "Completed FEniCSx chunk audio render chunk=%s samples=%d",
            chunk.id,
            len(samples),
        )
        logger.debug("Rendered chunk audio summary chunk=%s %s", chunk.id, _series_summary(samples))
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

    def _speaker_chunks(self, vocal_motor: VocalMotor, speaker_id: str) -> tuple[VocalMotorChunk, ...]:
        return _speaker_chunks(vocal_motor, speaker_id)

    def _render_worker_payload(
        self,
        *,
        payload: dict[str, object],
        output_wav_path: str | Path | None = None,
        progress_callback: ProgressCallback | None = None,
        progress_detail: str = "worker",
    ) -> tuple[tuple[float, ...], dict[str, object], Path | None]:
        python_executable = self.resolve_python_executable()
        diagnostics: dict[str, object]
        with tempfile.TemporaryDirectory(prefix=f"fithsavic-fenicsx-{payload['chunk_id']}-") as tmp_dir:
            tmp_path = Path(tmp_dir)
            input_path = tmp_path / "chunk.json"
            wav_path = Path(output_wav_path) if output_wav_path is not None else tmp_path / "chunk.wav"
            diagnostics_path = tmp_path / "diagnostics.json"
            logger.debug("Writing FEniCSx worker payload to %s", input_path)
            input_path.write_text(json.dumps(payload), encoding="utf-8")
            logger.info(
                "Launching FEniCSx worker chunk=%s python=%s",
                payload["chunk_id"],
                python_executable,
            )
            process = subprocess.Popen(
                [
                    str(python_executable),
                    str(self.worker_script_path),
                    str(input_path),
                    str(wav_path),
                    str(diagnostics_path),
                ],
                cwd=self.repo_root,
                env=self._worker_environment(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            stdout_queue: queue.Queue[str] = queue.Queue()
            stderr_queue: queue.Queue[str] = queue.Queue()

            def _pump_stream(stream, output_queue: queue.Queue[str]) -> None:
                if stream is None:
                    return
                for line in stream:
                    output_queue.put(line)

            stdout_thread = threading.Thread(
                target=_pump_stream,
                args=(process.stdout, stdout_queue),
                daemon=True,
            )
            stderr_thread = threading.Thread(
                target=_pump_stream,
                args=(process.stderr, stderr_queue),
                daemon=True,
            )
            stdout_thread.start()
            stderr_thread.start()

            last_progress: tuple[float, str, str] | None = None
            stdout_lines: list[str] = []
            stderr_lines: list[str] = []

            def _drain_worker_streams() -> None:
                nonlocal last_progress
                while True:
                    try:
                        line = stdout_queue.get_nowait()
                    except queue.Empty:
                        break
                    stripped = line.strip()
                    if not stripped:
                        continue
                    if stripped.startswith(f"{WORKER_PROGRESS_PREFIX}|"):
                        _, percent_text, absolute, detail = stripped.split("|", 3)
                        current_progress = (float(percent_text), absolute, detail)
                        if current_progress != last_progress:
                            emit_progress(
                                progress_callback,
                                task_id=f"solve-audio:{progress_detail}",
                                stage="solve-audio",
                                percent=current_progress[0],
                                absolute=current_progress[1],
                                detail=f"{progress_detail} {current_progress[2]}".strip(),
                            )
                            last_progress = current_progress
                    else:
                        stdout_lines.append(stripped)
                while True:
                    try:
                        line = stderr_queue.get_nowait()
                    except queue.Empty:
                        break
                    stripped = line.strip()
                    if stripped:
                        stderr_lines.append(stripped)

            while True:
                _drain_worker_streams()
                if process.poll() is not None:
                    break
                time.sleep(0.1)
            stdout_thread.join(timeout=1.0)
            stderr_thread.join(timeout=1.0)
            _drain_worker_streams()
            if process.returncode != 0:
                logger.critical(
                    "FEniCSx worker failed chunk=%s returncode=%d stderr=%s",
                    payload["chunk_id"],
                    process.returncode,
                    "\n".join(stderr_lines).strip() or "\n".join(stdout_lines).strip(),
                )
                raise RuntimeError(
                    "fenicsx worker failed with exit code "
                    f"{process.returncode}: "
                    f"{'\n'.join(stderr_lines).strip() or '\n'.join(stdout_lines).strip()}"
                )
            logger.debug("Reading FEniCSx diagnostics from %s", diagnostics_path)
            diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
            logger.debug("Worker diagnostics chunk=%s metrics=%s", payload["chunk_id"], diagnostics.get("metrics", {}))
            samples = _read_wav_samples(wav_path)
        return samples, diagnostics, (Path(output_wav_path) if output_wav_path is not None else None)

    def render_speaker_audio(
        self,
        vocal_motor: VocalMotor,
        speaker_id: str,
        *,
        sample_rate: int = 16000,
        output_wav_path: str | Path | None = None,
        start_chunk_id: str | None = None,
        end_chunk_id: str | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> SpeakerAudioRenderResult:
        if sample_rate <= 0:
            logger.error("Invalid speaker audio sample rate=%s for speaker=%s", sample_rate, speaker_id)
            raise ValueError("sample_rate must be positive")

        chunks = self._speaker_chunks(vocal_motor, speaker_id)
        if not chunks:
            logger.error("Requested speaker audio render for missing speaker=%s", speaker_id)
            raise ValueError(f"speaker '{speaker_id}' has no chunks in vocal motor")
        chunks, window_start, window_end = _select_speaker_window(
            chunks,
            start_chunk_id=start_chunk_id,
            end_chunk_id=end_chunk_id,
            start_time=start_time,
            end_time=end_time,
        )

        total_duration = window_end - window_start
        total_length = max(1, int(round(total_duration * sample_rate)))
        logger.info(
            "Rendering continuous speaker audio for speaker=%s chunks=%d sample_rate=%d total_duration=%s",
            speaker_id,
            len(chunks),
            sample_rate,
            total_duration,
        )
        total_chunks = max(1, len(chunks))
        emit_progress(
            progress_callback,
            task_id=f"assemble-audio:{speaker_id}",
            stage="assemble-audio",
            percent=0.0,
            absolute=f"0/{total_chunks} chunks",
            detail=speaker_id,
        )

        channels = {channel_name: [0.0] * total_length for channel_name in CHANNEL_NAMES}
        clacks: list[ClackRenderEvent] = []
        breaths: list[dict[str, float]] = []
        chunk_ranges: list[tuple[VocalMotorChunk, float, float, int, int]] = []
        for index, chunk in enumerate(chunks, start=1):
            chunk_window_start = max(window_start, chunk.start)
            chunk_window_end = min(window_end, chunk.start + chunk.duration)
            if chunk_window_end <= chunk_window_start:
                continue
            chunk_length = max(1, int(round((chunk_window_end - chunk_window_start) * sample_rate)))
            chunk_times = tuple(
                (chunk_window_start - chunk.start) + (index / sample_rate)
                for index in range(chunk_length)
            )
            chunk_channels = evaluate_chunk_channels(vocal_motor, chunk, chunk_times)
            start_index = int(round((chunk_window_start - window_start) * sample_rate))
            rendered_length = len(next(iter(chunk_channels.values()))) if chunk_channels else 0
            end_index = min(total_length, start_index + rendered_length)
            chunk_ranges.append((chunk, chunk_window_start, chunk_window_end, start_index, end_index))
            for channel_name, series in chunk_channels.items():
                writable = min(end_index - start_index, len(series))
                channels[channel_name][start_index:end_index] = list(series[:writable])
            clacks.extend(
                ClackRenderEvent(
                    speaker_id=chunk.speaker,
                    chunk_id=chunk.id,
                    absolute_t=chunk.start + clack.t,
                    local_t=(chunk.start + clack.t) - window_start,
                    closure_drive=clack.closure_drive,
                )
                for clack in chunk.channels.jaw.clacks
                if window_start <= (chunk.start + clack.t) <= window_end
            )
            breaths.extend(
                {
                    "start": (chunk.start + breath.start) - window_start,
                    "duration": breath.duration,
                    "drive": breath.drive,
                    "nasal_fraction": breath.nasal_fraction,
                }
                for breath in chunk.breaths
                if (chunk.start + breath.start) < window_end
                and ((chunk.start + breath.start + breath.duration) > window_start)
            )
            emit_progress(
                progress_callback,
                task_id=f"assemble-audio:{speaker_id}",
                stage="assemble-audio",
                percent=(100.0 * index / total_chunks),
                absolute=f"{index}/{total_chunks} chunks",
                detail=f"{speaker_id} {chunk.id}",
            )

        payload = {
            "speaker_id": speaker_id,
            "chunk_id": f"speaker_{speaker_id}",
            "sample_rate": sample_rate,
            "seed": _stable_seed(speaker_id, "speaker", str(sample_rate)),
            "speaker": self._speaker_schema(vocal_motor, speaker_id),
            "settings": self.acoustic_settings.to_payload(),
            "channels": {channel_name: series for channel_name, series in channels.items()},
            "clacks": [
                {
                    "absolute_t": clack.absolute_t,
                    "local_t": clack.local_t,
                    "closure_drive": clack.closure_drive,
                }
                for clack in clacks
            ],
            "breaths": breaths,
        }
        emit_progress(
            progress_callback,
            task_id=f"solve-audio:{speaker_id}",
            stage="solve-audio",
            percent=0.0,
            absolute=f"{speaker_id} worker",
            detail="launching",
        )
        samples, diagnostics, wav_path = self._render_worker_payload(
            payload=payload,
            output_wav_path=output_wav_path,
            progress_callback=progress_callback,
            progress_detail=speaker_id,
        )
        emit_progress(
            progress_callback,
            task_id=f"solve-audio:{speaker_id}",
            stage="solve-audio",
            percent=100.0,
            absolute=f"{speaker_id} worker",
            detail="completed",
        )

        chunk_renders: list[ChunkAudioRenderResult] = []
        total_finalize_steps = max(1, len(chunk_ranges) + (1 if wav_path is not None else 0))
        completed_finalize_steps = 0
        emit_progress(
            progress_callback,
            task_id=f"finalize-audio:{speaker_id}",
            stage="finalize-audio",
            percent=0.0,
            absolute=f"0/{total_finalize_steps} steps",
            detail=speaker_id,
        )
        for chunk, chunk_window_start, chunk_window_end, start_index, end_index in chunk_ranges:
            chunk_samples = tuple(samples[start_index:end_index])
            chunk_clacks = tuple(
                ClackRenderEvent(
                    speaker_id=clack.speaker_id,
                    chunk_id=clack.chunk_id,
                    absolute_t=clack.absolute_t,
                    local_t=clack.absolute_t - chunk_window_start,
                    closure_drive=clack.closure_drive,
                )
                for clack in clacks
                if clack.chunk_id == chunk.id
            )
            chunk_renders.append(
                ChunkAudioRenderResult(
                    backend_name=self.name,
                    speaker_id=speaker_id,
                    chunk_id=chunk.id,
                    start=chunk_window_start,
                    duration=chunk_window_end - chunk_window_start,
                    sample_rate=sample_rate,
                    samples=chunk_samples,
                    clacks=chunk_clacks,
                    wav_path=None,
                    extra={"diagnostics": diagnostics},
                )
            )
            completed_finalize_steps += 1
            emit_progress(
                progress_callback,
                task_id=f"finalize-audio:{speaker_id}",
                stage="finalize-audio",
                percent=(100.0 * completed_finalize_steps / total_finalize_steps),
                absolute=f"{completed_finalize_steps}/{total_finalize_steps} steps",
                detail=f"{speaker_id} {chunk.id}",
            )

        if wav_path is not None:
            _write_wav(samples, sample_rate, wav_path)
            completed_finalize_steps += 1
            emit_progress(
                progress_callback,
                task_id=f"finalize-audio:{speaker_id}",
                stage="finalize-audio",
                percent=(100.0 * completed_finalize_steps / total_finalize_steps),
                absolute=f"{completed_finalize_steps}/{total_finalize_steps} steps",
                detail=f"{speaker_id} speaker wav",
            )

        return SpeakerAudioRenderResult(
            backend_name=self.name,
            speaker_id=speaker_id,
            start=window_start,
            duration=total_duration,
            sample_rate=sample_rate,
            samples=samples,
            clacks=tuple(sorted(clacks, key=lambda item: item.absolute_t)),
            chunks=tuple(chunk_renders),
            wav_path=wav_path,
            extra={
                "diagnostics": diagnostics,
                "worker_python": str(self.resolve_python_executable()),
                "worker_script": str(self.worker_script_path),
                "breath_count": len(breaths),
            },
        )
