from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from pathlib import Path
import time
from typing import Callable
import wave

from src.core.speech_models import Signal, VocalMotor, VocalMotorChunk
from src.logging_utils import get_logger
from src.progress import ProgressCallback, emit_progress


logger = get_logger(__name__)


CHANNEL_NAMES = (
    "respiration.air_sac_pressure_drive",
    "respiration.expiratory_drive",
    "respiration.inspiratory_brake",
    "syrinx_left.labial_tension",
    "syrinx_left.medial_adduction",
    "syrinx_left.lateral_abduction",
    "syrinx_right.labial_tension",
    "syrinx_right.medial_adduction",
    "syrinx_right.lateral_abduction",
    "upper_tract.laryngeal_aperture",
    "tongue.protraction",
    "tongue.retraction",
    "tongue.elevation",
    "tongue.depression",
    "tongue.arching",
    "tongue.tip_constriction",
    "jaw.position",
    "jaw.clack_drive",
)
CONTROL_SAMPLING_PROGRESS_INTERVAL_S = 5.0


def _series_summary(values: list[float] | tuple[float, ...]) -> str:
    if not values:
        return "empty"
    return (
        f"n={len(values)} "
        f"min={min(values):.6g} "
        f"max={max(values):.6g} "
        f"first={values[0]:.6g} "
        f"last={values[-1]:.6g}"
    )


def _emit_control_sampling_progress(
    *,
    chunk_id: str,
    channel_name: str,
    sample_index: int,
    total_samples: int,
    elapsed_s: float,
) -> None:
    percent = (100.0 * sample_index / total_samples) if total_samples else 100.0
    message = (
        "CONTROL SAMPLING PROGRESS "
        f"chunk={chunk_id} "
        f"channel={channel_name} "
        f"sample={sample_index}/{total_samples} "
        f"percent={percent:.1f}% "
        f"elapsed={elapsed_s:.1f}s"
    )
    print(message, flush=True)
    logger.info(message)


@dataclass(frozen=True)
class ClackRenderEvent:
    speaker_id: str
    chunk_id: str
    absolute_t: float
    local_t: float
    closure_drive: float


@dataclass(frozen=True)
class ChunkRenderResult:
    backend_name: str
    speaker_id: str
    chunk_id: str
    start: float
    duration: float
    time_step: float
    sample_times: tuple[float, ...]
    channels: dict[str, tuple[float, ...]]
    clacks: tuple[ClackRenderEvent, ...]
    extra: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SpeakerRenderResult:
    backend_name: str
    speaker_id: str
    start: float
    duration: float
    time_step: float
    sample_times: tuple[float, ...]
    channels: dict[str, tuple[float, ...]]
    clacks: tuple[ClackRenderEvent, ...]
    chunks: tuple[ChunkRenderResult, ...]
    extra: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class DocumentRenderResult:
    backend_name: str
    time_step: float
    speakers: dict[str, SpeakerRenderResult]
    extra: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkAudioRenderResult:
    backend_name: str
    speaker_id: str
    chunk_id: str
    start: float
    duration: float
    sample_rate: int
    samples: tuple[float, ...]
    clacks: tuple[ClackRenderEvent, ...]
    wav_path: Path | None = None
    extra: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SpeakerAudioRenderResult:
    backend_name: str
    speaker_id: str
    start: float
    duration: float
    sample_rate: int
    samples: tuple[float, ...]
    clacks: tuple[ClackRenderEvent, ...]
    chunks: tuple[ChunkAudioRenderResult, ...]
    wav_path: Path | None = None
    extra: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class DocumentAudioRenderResult:
    backend_name: str
    sample_rate: int
    speakers: dict[str, SpeakerAudioRenderResult]
    samples: tuple[float, ...]
    wav_path: Path | None = None
    extra: dict[str, object] = field(default_factory=dict)


def uniform_sample_times(duration: float, time_step: float) -> tuple[float, ...]:
    if time_step <= 0:
        logger.error("Requested sample times with non-positive time_step=%s", time_step)
        raise ValueError("time_step must be positive")
    if duration < 0:
        logger.error("Requested sample times with negative duration=%s", duration)
        raise ValueError("duration must be non-negative")
    if duration == 0:
        logger.warning("Requested sample times for zero-duration interval")
        return (0.0,)
    count = max(1, int(round(duration / time_step)))
    times = [index * time_step for index in range(count + 1)]
    if times[-1] < duration:
        times.append(duration)
    else:
        times[-1] = duration
    return tuple(times)


def evaluate_chunk_channels(
    vocal_motor: VocalMotor,
    chunk: VocalMotorChunk,
    sample_times: tuple[float, ...],
) -> dict[str, tuple[float, ...]]:
    logger.info(
        "Generating control function data from vocal_motor chunk=%s speaker=%s channels=%d samples=%d",
        chunk.id,
        chunk.speaker,
        len(CHANNEL_NAMES),
        len(sample_times),
    )
    context = vocal_motor.expression_context
    values: dict[str, list[float]] = {channel_name: [] for channel_name in CHANNEL_NAMES}

    accessors: dict[str, Callable[[VocalMotorChunk], Signal]] = {
        "respiration.air_sac_pressure_drive": lambda current: current.channels.respiration.air_sac_pressure_drive,
        "respiration.expiratory_drive": lambda current: current.channels.respiration.expiratory_drive,
        "respiration.inspiratory_brake": lambda current: current.channels.respiration.inspiratory_brake,
        "syrinx_left.labial_tension": lambda current: current.channels.syrinx_left.labial_tension,
        "syrinx_left.medial_adduction": lambda current: current.channels.syrinx_left.medial_adduction,
        "syrinx_left.lateral_abduction": lambda current: current.channels.syrinx_left.lateral_abduction,
        "syrinx_right.labial_tension": lambda current: current.channels.syrinx_right.labial_tension,
        "syrinx_right.medial_adduction": lambda current: current.channels.syrinx_right.medial_adduction,
        "syrinx_right.lateral_abduction": lambda current: current.channels.syrinx_right.lateral_abduction,
        "upper_tract.laryngeal_aperture": lambda current: current.channels.upper_tract.laryngeal_aperture,
        "tongue.protraction": lambda current: current.channels.tongue.protraction,
        "tongue.retraction": lambda current: current.channels.tongue.retraction,
        "tongue.elevation": lambda current: current.channels.tongue.elevation,
        "tongue.depression": lambda current: current.channels.tongue.depression,
        "tongue.arching": lambda current: current.channels.tongue.arching,
        "tongue.tip_constriction": lambda current: current.channels.tongue.tip_constriction,
        "jaw.position": lambda current: current.channels.jaw.position,
    }

    signal_map = {channel_name: accessor(chunk) for channel_name, accessor in accessors.items()}
    clack_by_time = {clack.t: clack.closure_drive for clack in chunk.channels.jaw.clacks}
    clamped_sample_times = tuple(max(0.0, min(chunk.duration, sample_t)) for sample_t in sample_times)

    logger.debug(
        "Prepared signal map for chunk=%s: %s",
        chunk.id,
        ", ".join(signal_map.keys()),
    )
    for channel_index, (channel_name, signal) in enumerate(signal_map.items(), start=1):
        logger.debug(
            "Evaluating channel %d/%d chunk=%s channel=%s piecewise=%s",
            channel_index,
            len(signal_map),
            chunk.id,
            channel_name,
            signal.is_piecewise,
        )
        compiled_evaluator = signal.compile_evaluator(context, end=chunk.duration)
        logger.debug("Compiled runtime SymPy evaluator for chunk=%s channel=%s", chunk.id, channel_name)
        series: list[float] = []
        started_at = time.monotonic()
        next_progress_at = started_at + CONTROL_SAMPLING_PROGRESS_INTERVAL_S
        total_samples = len(clamped_sample_times)
        for sample_index, local_t in enumerate(clamped_sample_times, start=1):
            series.append(compiled_evaluator(local_t))
            now = time.monotonic()
            if now >= next_progress_at:
                _emit_control_sampling_progress(
                    chunk_id=chunk.id,
                    channel_name=channel_name,
                    sample_index=sample_index,
                    total_samples=total_samples,
                    elapsed_s=now - started_at,
                )
                while now >= next_progress_at:
                    next_progress_at += CONTROL_SAMPLING_PROGRESS_INTERVAL_S
        values[channel_name].extend(series)
        logger.debug(
            "Evaluated channel %s for chunk=%s %s",
            channel_name,
            chunk.id,
            _series_summary(series),
        )

    logger.debug("Evaluating clack drive channel for chunk=%s clacks=%d", chunk.id, len(clack_by_time))
    clack_series = [clack_by_time.get(local_t, 0.0) for local_t in clamped_sample_times]
    values["jaw.clack_drive"].extend(clack_series)
    logger.debug(
        "Evaluated channel jaw.clack_drive for chunk=%s %s",
        chunk.id,
        _series_summary(clack_series),
    )

    logger.info(
        "Finished control function data generation for chunk=%s speaker=%s",
        chunk.id,
        chunk.speaker,
    )
    return {channel_name: tuple(series) for channel_name, series in values.items()}


def _mix_samples(length: int, segments: list[tuple[int, tuple[float, ...]]]) -> tuple[float, ...]:
    logger.debug("Mixing %d sample segments into buffer length=%d", len(segments), length)
    mixed = [0.0] * length
    for start_index, samples in segments:
        for offset, value in enumerate(samples):
            target = start_index + offset
            if 0 <= target < length:
                mixed[target] += float(value)
    return tuple(mixed)


def _write_wav(samples: tuple[float, ...], sample_rate: int, wav_path: Path) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Writing WAV file path=%s sample_rate=%d samples=%d", wav_path, sample_rate, len(samples))
    peak = max((abs(sample) for sample in samples), default=0.0)
    scale = 32767.0 if peak <= 1.0 else 32767.0 / peak
    pcm_frames = bytearray()
    for sample in samples:
        clamped = max(-1.0, min(1.0, sample * scale / 32767.0))
        encoded = int(round(clamped * 32767.0))
        pcm_frames.extend(encoded.to_bytes(2, byteorder="little", signed=True))

    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(bytes(pcm_frames))


def _speaker_chunks(vocal_motor: VocalMotor, speaker_id: str) -> tuple[VocalMotorChunk, ...]:
    return tuple(
        chunk
        for chunk in sorted(vocal_motor.chunks, key=lambda item: item.start)
        if chunk.speaker == speaker_id
    )


def _select_speaker_window(
    chunks: tuple[VocalMotorChunk, ...],
    *,
    start_chunk_id: str | None = None,
    end_chunk_id: str | None = None,
    start_time: float | None = None,
    end_time: float | None = None,
) -> tuple[tuple[VocalMotorChunk, ...], float, float]:
    if not chunks:
        raise ValueError("speaker has no chunks")

    chunk_index = {chunk.id: index for index, chunk in enumerate(chunks)}
    start_index = 0 if start_chunk_id is None else chunk_index[start_chunk_id]
    end_index = (len(chunks) - 1) if end_chunk_id is None else chunk_index[end_chunk_id]
    if end_index < start_index:
        raise ValueError("end chunk must not precede start chunk")

    selected = chunks[start_index:end_index + 1]
    window_start = selected[0].start if start_time is None else max(selected[0].start, start_time)
    window_end = max(chunk.start + chunk.duration for chunk in selected) if end_time is None else min(
        max(chunk.start + chunk.duration for chunk in selected),
        end_time,
    )
    if window_end <= window_start:
        raise ValueError("render window must have positive duration")

    intersecting = tuple(
        chunk
        for chunk in selected
        if (chunk.start < window_end) and ((chunk.start + chunk.duration) > window_start)
    )
    if not intersecting:
        raise ValueError("render window does not include any speaker chunks")
    return intersecting, window_start, window_end


def _speaker_render_window_duration(chunks: tuple[VocalMotorChunk, ...]) -> float:
    if not chunks:
        return 0.0
    start = min(chunk.start for chunk in chunks)
    end = max(chunk.start + chunk.duration for chunk in chunks)
    return max(0.0, end - start)


def _speaker_stage_task_id(stage: str, speaker_id: str) -> str:
    return f"{stage}:{speaker_id}"


class SpeechBackend(ABC):
    name = "speech-backend"

    def __init__(self, *, time_step: float) -> None:
        if time_step <= 0:
            logger.critical("Backend initialized with invalid time_step=%s", time_step)
            raise ValueError("time_step must be positive")
        self.time_step = float(time_step)
        logger.debug("Initialized backend %s with time_step=%s", self.name, self.time_step)

    def _render_chunk_controls(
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
        )

    @abstractmethod
    def _render_chunk_audio(
        self,
        vocal_motor: VocalMotor,
        chunk: VocalMotorChunk,
        *,
        sample_rate: int = 16000,
        output_wav_path: str | Path | None = None,
    ) -> ChunkAudioRenderResult:
        raise NotImplementedError

    def render_speaker(
        self,
        vocal_motor: VocalMotor,
        speaker_id: str,
        *,
        start_chunk_id: str | None = None,
        end_chunk_id: str | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> SpeakerRenderResult:
        chunks = _speaker_chunks(vocal_motor, speaker_id)
        if not chunks:
            logger.error("Requested speaker render for missing speaker=%s", speaker_id)
            raise ValueError(f"speaker '{speaker_id}' has no chunks in vocal motor")
        chunks, window_start, window_end = _select_speaker_window(
            chunks,
            start_chunk_id=start_chunk_id,
            end_chunk_id=end_chunk_id,
            start_time=start_time,
            end_time=end_time,
        )

        logger.info("Rendering speaker control timeline for speaker=%s chunks=%d", speaker_id, len(chunks))
        emit_progress(
            progress_callback,
            task_id=f"render-controls:{speaker_id}",
            stage="render-controls",
            percent=0.0,
            absolute=f"0/{len(chunks)} chunks",
            detail=speaker_id,
        )
        rendered_chunks = tuple(self._render_chunk_controls(vocal_motor, chunk) for chunk in chunks)
        emit_progress(
            progress_callback,
            task_id=f"render-controls:{speaker_id}",
            stage="render-controls",
            percent=100.0,
            absolute=f"{len(chunks)}/{len(chunks)} chunks",
            detail=speaker_id,
        )
        duration = window_end - window_start
        sample_times = uniform_sample_times(duration, self.time_step)
        channel_samples = {channel_name: [0.0] * len(sample_times) for channel_name in CHANNEL_NAMES}

        clack_events: list[ClackRenderEvent] = []
        for render in rendered_chunks:
            clack_events.extend(
                clack for clack in render.clacks if window_start <= clack.absolute_t <= window_end
            )
            for local_index, local_t in enumerate(render.sample_times):
                absolute_t = min(window_end, render.start + local_t)
                if absolute_t < window_start:
                    continue
                absolute_index = min(
                    len(sample_times) - 1,
                    int(round((absolute_t - window_start) / self.time_step)),
                )
                for channel_name, series in render.channels.items():
                    channel_samples[channel_name][absolute_index] = series[local_index]

        return SpeakerRenderResult(
            backend_name=self.name,
            speaker_id=speaker_id,
            start=window_start,
            duration=duration,
            time_step=self.time_step,
            sample_times=sample_times,
            channels={channel_name: tuple(series) for channel_name, series in channel_samples.items()},
            clacks=tuple(sorted(clack_events, key=lambda item: item.absolute_t)),
            chunks=rendered_chunks,
        )

    def render_document(self, vocal_motor: VocalMotor) -> DocumentRenderResult:
        speaker_ids = tuple(dict.fromkeys(chunk.speaker for chunk in vocal_motor.chunks))
        logger.info("Rendering control document for %d speakers", len(speaker_ids))
        rendered = {
            speaker_id: self.render_speaker(vocal_motor, speaker_id)
            for speaker_id in speaker_ids
        }
        return DocumentRenderResult(
            backend_name=self.name,
            time_step=self.time_step,
            speakers=rendered,
        )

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
        chunks = _speaker_chunks(vocal_motor, speaker_id)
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

        logger.info(
            "Rendering speaker audio for speaker=%s chunks=%d sample_rate=%d",
            speaker_id,
            len(chunks),
            sample_rate,
        )
        emit_progress(
            progress_callback,
            stage="render-audio",
            percent=0.0,
            absolute=f"0/{len(chunks)} chunks",
            detail=speaker_id,
        )
        rendered_chunks = tuple(
            self._render_chunk_audio(vocal_motor, chunk, sample_rate=sample_rate)
            for chunk in chunks
        )
        emit_progress(
            progress_callback,
            stage="render-audio",
            percent=100.0,
            absolute=f"{len(chunks)}/{len(chunks)} chunks",
            detail=speaker_id,
        )
        total_duration = window_end - window_start
        total_length = max(1, int(round(total_duration * sample_rate)))
        samples = _mix_samples(
            total_length,
            [
                (int(round((chunk.start - window_start) * sample_rate)), render.samples)
                for chunk, render in zip(chunks, rendered_chunks, strict=True)
            ],
        )
        wav_path = Path(output_wav_path) if output_wav_path is not None else None
        if wav_path is not None:
            _write_wav(samples, sample_rate, wav_path)

        return SpeakerAudioRenderResult(
            backend_name=self.name,
            speaker_id=speaker_id,
            start=window_start,
            duration=total_duration,
            sample_rate=sample_rate,
            samples=samples,
            clacks=tuple(
                sorted(
                    [
                        clack
                        for render in rendered_chunks
                        for clack in render.clacks
                        if window_start <= clack.absolute_t <= window_end
                    ],
                    key=lambda item: item.absolute_t,
                )
            ),
            chunks=rendered_chunks,
            wav_path=wav_path,
        )

    def render_document_audio(
        self,
        vocal_motor: VocalMotor,
        *,
        sample_rate: int = 16000,
        output_wav_path: str | Path | None = None,
        output_parts_dir: str | Path | None = None,
        keep_chunk_wavs: bool = False,
        progress_callback: ProgressCallback | None = None,
    ) -> DocumentAudioRenderResult:
        speaker_ids = tuple(dict.fromkeys(chunk.speaker for chunk in vocal_motor.chunks))
        logger.info(
            "Rendering document audio for %d speakers at sample_rate=%d",
            len(speaker_ids),
            sample_rate,
        )
        total_speakers = max(1, len(speaker_ids))
        speaker_weights = {
            speaker_id: max(1e-9, _speaker_render_window_duration(_speaker_chunks(vocal_motor, speaker_id)))
            for speaker_id in speaker_ids
        }
        total_weight = sum(speaker_weights.values()) or float(total_speakers)
        stage_weights = {
            "assemble-audio": 0.18,
            "solve-audio": 0.76,
            "finalize-audio": 0.06,
        }
        speaker_stage_progress = {
            speaker_id: {stage_name: 0.0 for stage_name in stage_weights}
            for speaker_id in speaker_ids
        }
        total_speaker_steps = max(1, len(speaker_ids) * len(stage_weights))

        def _emit_render_rollup(detail: str) -> None:
            weighted = 0.0
            completed_steps = 0
            for current_speaker_id in speaker_ids:
                weighted += speaker_weights[current_speaker_id] * sum(
                    stage_weights[stage_name]
                    * (speaker_stage_progress[current_speaker_id][stage_name] / 100.0)
                    for stage_name in stage_weights
                )
                completed_steps += sum(
                    1
                    for stage_name in stage_weights
                    if speaker_stage_progress[current_speaker_id][stage_name] >= 100.0
                )
            emit_progress(
                progress_callback,
                task_id="render:document",
                stage="render",
                percent=(100.0 * weighted / total_weight),
                absolute=f"{completed_steps}/{total_speaker_steps} speaker steps",
                detail=detail,
            )

        def _document_progress(update: object) -> None:
            if progress_callback is None:
                return
            progress_callback(update)
            if not hasattr(update, "task_id") or not hasattr(update, "stage"):
                return
            stage_name = str(update.stage)
            if stage_name not in stage_weights:
                return
            task_id = str(update.task_id or stage_name)
            for speaker_id in speaker_ids:
                if task_id == _speaker_stage_task_id(stage_name, speaker_id):
                    speaker_stage_progress[speaker_id][stage_name] = float(update.percent)
                    _emit_render_rollup(f"{speaker_id} {stage_name}")
                    break

        emit_progress(
            progress_callback,
            task_id="render:document",
            stage="render",
            percent=0.0,
            absolute=f"0/{total_speaker_steps} speaker steps",
            detail="initializing",
        )
        speakers = {}
        for speaker_id in speaker_ids:
            speakers[speaker_id] = self.render_speaker_audio(
                vocal_motor,
                speaker_id,
                sample_rate=sample_rate,
                progress_callback=_document_progress,
            )
        _emit_render_rollup("speakers complete")
        parts_dir = Path(output_parts_dir) if output_parts_dir is not None else None
        if parts_dir is not None:
            parts_dir.mkdir(parents=True, exist_ok=True)
            written_speakers = {}
            for speaker_id, render in speakers.items():
                emit_progress(
                    progress_callback,
                    task_id=f"write-parts:{speaker_id}",
                    stage="write-parts",
                    percent=0.0,
                    absolute="0/1 speaker",
                    detail=speaker_id,
                )
                written_speakers[speaker_id] = self._write_speaker_parts(
                    render,
                    parts_dir=parts_dir,
                    keep_chunk_wavs=keep_chunk_wavs,
                )
                emit_progress(
                    progress_callback,
                    task_id=f"write-parts:{speaker_id}",
                    stage="write-parts",
                    percent=100.0,
                    absolute="1/1 speaker",
                    detail=speaker_id,
                )
            speakers = written_speakers
        emit_progress(
            progress_callback,
            task_id="mix-document",
            stage="mix-document",
            percent=0.0,
            absolute="0/1 mix",
            detail="combining speakers",
        )
        total_length = max((len(render.samples) for render in speakers.values()), default=1)
        samples = _mix_samples(
            total_length,
            [(0, render.samples) for render in speakers.values()],
        )
        emit_progress(
            progress_callback,
            task_id="mix-document",
            stage="mix-document",
            percent=100.0,
            absolute="1/1 mix",
            detail="combined",
        )
        wav_path = Path(output_wav_path) if output_wav_path is not None else None
        if wav_path is not None:
            emit_progress(
                progress_callback,
                task_id="write-master",
                stage="write-master",
                percent=0.0,
                absolute="0/1 files",
                detail=str(wav_path.name),
            )
            _write_wav(samples, sample_rate, wav_path)
            emit_progress(
                progress_callback,
                task_id="write-master",
                stage="write-master",
                percent=100.0,
                absolute="1/1 files",
                detail=str(wav_path.name),
            )

        return DocumentAudioRenderResult(
            backend_name=self.name,
            sample_rate=sample_rate,
            speakers=speakers,
            samples=samples,
            wav_path=wav_path,
        )

    def _write_speaker_parts(
        self,
        render: SpeakerAudioRenderResult,
        *,
        parts_dir: Path,
        keep_chunk_wavs: bool,
    ) -> SpeakerAudioRenderResult:
        speaker_wav_path = parts_dir / f"{render.speaker_id}.wav"
        _write_wav(render.samples, render.sample_rate, speaker_wav_path)

        chunk_renders = render.chunks
        if keep_chunk_wavs:
            chunk_dir = parts_dir / render.speaker_id / "chunks"
            chunk_dir.mkdir(parents=True, exist_ok=True)
            chunk_renders = tuple(
                replace(
                    chunk_render,
                    wav_path=(chunk_dir / f"{chunk_render.chunk_id}.wav"),
                )
                for chunk_render in render.chunks
            )
            for chunk_render in chunk_renders:
                _write_wav(chunk_render.samples, chunk_render.sample_rate, chunk_render.wav_path)

        return replace(
            render,
            wav_path=speaker_wav_path,
            chunks=chunk_renders,
        )
