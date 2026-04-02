from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from pathlib import Path
import time
from typing import Callable, Literal
import wave

from src.core.speech_models import (
    BreathSection,
    Channels,
    Jaw,
    Respiration,
    Signal,
    Speaker,
    SyrinxSide,
    Tongue,
    UpperTract,
    VocalMotor,
    VocalMotorChunk,
)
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
MIN_BREATH_REST_S = 0.08
BREATH_REST_MARGIN_S = 0.02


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
class RespirationDirective:
    start: float
    duration: float
    drive: float
    nasal_fraction: float
    phase_hint: str | None = None
    gap_rate_hz: float | None = None
    annotations: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SpeakerRenderRange:
    range_id: str
    kind: Literal["chunk", "gap"]
    speaker_id: str
    start: float
    end: float
    duration: float
    chunk_id: str | None
    payload_duration: float
    payload_offset: float
    channels: Channels
    breaths: tuple[BreathSection, ...]
    respiration: tuple[RespirationDirective, ...] = ()
    annotations: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class SpeakerRenderPlan:
    speaker_id: str
    window_start: float
    window_end: float
    ranges: tuple[SpeakerRenderRange, ...]
    annotations: dict[str, object] = field(default_factory=dict)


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


def _chunk_range_kind(chunk: VocalMotorChunk) -> Literal["chunk", "gap"]:
    attrs = chunk.metadata.attrs or {}
    if attrs.get("kind") == "breath_gap" or "generated_breath_gap" in chunk.metadata.tags:
        return "gap"
    return "chunk"


def _chunk_range_annotations(chunk: VocalMotorChunk) -> dict[str, object]:
    annotations = dict(chunk.metadata.attrs or {})
    if "generated_breath_gap" in chunk.metadata.tags:
        annotations.setdefault("generated_breath_gap", True)
    return annotations


def _neutral_gap_channels() -> Channels:
    return Channels(
        respiration=Respiration(
            air_sac_pressure_drive=Signal.constant(0.08),
            expiratory_drive=Signal.constant(0.0),
            inspiratory_brake=Signal.constant(0.0),
        ),
        syrinx_left=SyrinxSide(
            labial_tension=Signal.constant(0.02),
            medial_adduction=Signal.constant(0.08),
            lateral_abduction=Signal.constant(0.32),
        ),
        syrinx_right=SyrinxSide(
            labial_tension=Signal.constant(0.02),
            medial_adduction=Signal.constant(0.08),
            lateral_abduction=Signal.constant(0.32),
        ),
        upper_tract=UpperTract(
            laryngeal_aperture=Signal.constant(0.8),
        ),
        tongue=Tongue(
            protraction=Signal.constant(0.18),
            retraction=Signal.constant(0.18),
            elevation=Signal.constant(0.14),
            depression=Signal.constant(0.14),
            arching=Signal.constant(0.16),
            tip_constriction=Signal.constant(0.08),
        ),
        jaw=Jaw(
            position=Signal.constant(0.14),
            clacks=[],
        ),
    )


def _clip_respiration_directives(render_range: SpeakerRenderRange) -> tuple[RespirationDirective, ...]:
    directives: list[RespirationDirective] = []
    source_start = render_range.payload_offset
    source_end = render_range.payload_offset + render_range.duration
    for breath in render_range.breaths:
        overlap_start = max(float(breath.start), source_start)
        overlap_end = min(float(breath.start + breath.duration), source_end)
        if overlap_end <= overlap_start:
            continue
        directives.append(
            RespirationDirective(
                start=round(overlap_start - source_start, 6),
                duration=round(overlap_end - overlap_start, 6),
                drive=round(float(breath.drive), 6),
                nasal_fraction=round(float(breath.nasal_fraction), 6),
                annotations={
                    "source": "range_breaths",
                    "range_kind": render_range.kind,
                },
            )
        )
    return tuple(directives)


def _implicit_gap_respiration(
    render_range: SpeakerRenderRange,
    speaker: Speaker | None,
    next_due_abs: float | None,
) -> tuple[tuple[RespirationDirective, ...], float | None]:
    if render_range.kind != "gap" or speaker is None or speaker.breath_profile is None:
        return (), next_due_abs

    profile = speaker.breath_profile
    due_abs = next_due_abs if next_due_abs is not None else (render_range.start + profile.cadence_s)
    minimum_gap = max(MIN_BREATH_REST_S, min(profile.section_s * 0.7, 0.16))
    if render_range.duration < minimum_gap or render_range.end < due_abs:
        return (), due_abs

    usable_duration = min(
        profile.section_s,
        max(0.0, render_range.duration - (2.0 * BREATH_REST_MARGIN_S)),
    )
    if usable_duration <= 0.0:
        return (), due_abs

    local_start = max(BREATH_REST_MARGIN_S, due_abs - render_range.start)
    latest_local_start = render_range.duration - BREATH_REST_MARGIN_S - usable_duration
    if latest_local_start < local_start:
        return (), due_abs

    directive = RespirationDirective(
        start=round(local_start, 6),
        duration=round(usable_duration, 6),
        drive=round(float(profile.volume), 6),
        nasal_fraction=round(float(profile.nasal_fraction), 6),
        gap_rate_hz=round(1.0 / float(profile.cadence_s), 6),
        annotations={"source": "speaker_profile_fallback"},
    )
    return (directive,), (render_range.start + local_start + profile.cadence_s)


def _normalize_range_respiration(
    render_range: SpeakerRenderRange,
    speaker: Speaker | None,
    next_due_abs: float | None,
) -> tuple[tuple[RespirationDirective, ...], float | None]:
    explicit = _clip_respiration_directives(render_range)
    if explicit:
        if speaker is not None and speaker.breath_profile is not None:
            next_due_abs = render_range.start + explicit[-1].start + speaker.breath_profile.cadence_s
        return explicit, next_due_abs
    return _implicit_gap_respiration(render_range, speaker, next_due_abs)


def _evaluate_channels(
    *,
    payload_id: str,
    speaker_id: str,
    payload_duration: float,
    render_duration: float,
    payload_offset: float,
    channels: Channels,
    context,
    sample_times: tuple[float, ...],
) -> dict[str, tuple[float, ...]]:
    logger.info(
        "Generating control function data from payload=%s speaker=%s channels=%d samples=%d",
        payload_id,
        speaker_id,
        len(CHANNEL_NAMES),
        len(sample_times),
    )
    values: dict[str, list[float]] = {channel_name: [] for channel_name in CHANNEL_NAMES}

    accessors: dict[str, Callable[[Channels], Signal]] = {
        "respiration.air_sac_pressure_drive": lambda current: current.respiration.air_sac_pressure_drive,
        "respiration.expiratory_drive": lambda current: current.respiration.expiratory_drive,
        "respiration.inspiratory_brake": lambda current: current.respiration.inspiratory_brake,
        "syrinx_left.labial_tension": lambda current: current.syrinx_left.labial_tension,
        "syrinx_left.medial_adduction": lambda current: current.syrinx_left.medial_adduction,
        "syrinx_left.lateral_abduction": lambda current: current.syrinx_left.lateral_abduction,
        "syrinx_right.labial_tension": lambda current: current.syrinx_right.labial_tension,
        "syrinx_right.medial_adduction": lambda current: current.syrinx_right.medial_adduction,
        "syrinx_right.lateral_abduction": lambda current: current.syrinx_right.lateral_abduction,
        "upper_tract.laryngeal_aperture": lambda current: current.upper_tract.laryngeal_aperture,
        "tongue.protraction": lambda current: current.tongue.protraction,
        "tongue.retraction": lambda current: current.tongue.retraction,
        "tongue.elevation": lambda current: current.tongue.elevation,
        "tongue.depression": lambda current: current.tongue.depression,
        "tongue.arching": lambda current: current.tongue.arching,
        "tongue.tip_constriction": lambda current: current.tongue.tip_constriction,
        "jaw.position": lambda current: current.jaw.position,
    }

    signal_map = {channel_name: accessor(channels) for channel_name, accessor in accessors.items()}
    clamped_sample_times = tuple(max(0.0, min(render_duration, sample_t)) for sample_t in sample_times)
    source_sample_times = tuple(
        max(0.0, min(payload_duration, payload_offset + sample_t))
        for sample_t in clamped_sample_times
    )
    clack_by_time = {
        round(clack.t - payload_offset, 9): clack.closure_drive
        for clack in channels.jaw.clacks
        if payload_offset <= clack.t <= (payload_offset + render_duration)
    }

    logger.debug(
        "Prepared signal map for payload=%s: %s",
        payload_id,
        ", ".join(signal_map.keys()),
    )
    for channel_index, (channel_name, signal) in enumerate(signal_map.items(), start=1):
        logger.debug(
            "Evaluating channel %d/%d payload=%s channel=%s piecewise=%s",
            channel_index,
            len(signal_map),
            payload_id,
            channel_name,
            signal.is_piecewise,
        )
        compiled_evaluator = signal.compile_evaluator(context, end=payload_duration)
        logger.debug("Compiled runtime SymPy evaluator for payload=%s channel=%s", payload_id, channel_name)
        series: list[float] = []
        started_at = time.monotonic()
        next_progress_at = started_at + CONTROL_SAMPLING_PROGRESS_INTERVAL_S
        total_samples = len(source_sample_times)
        for sample_index, local_t in enumerate(source_sample_times, start=1):
            series.append(compiled_evaluator(local_t))
            now = time.monotonic()
            if now >= next_progress_at:
                _emit_control_sampling_progress(
                    chunk_id=payload_id,
                    channel_name=channel_name,
                    sample_index=sample_index,
                    total_samples=total_samples,
                    elapsed_s=now - started_at,
                )
                while now >= next_progress_at:
                    next_progress_at += CONTROL_SAMPLING_PROGRESS_INTERVAL_S
        values[channel_name].extend(series)
        logger.debug(
            "Evaluated channel %s for payload=%s %s",
            channel_name,
            payload_id,
            _series_summary(series),
        )

    logger.debug("Evaluating clack drive channel for payload=%s clacks=%d", payload_id, len(clack_by_time))
    clack_series = [clack_by_time.get(round(local_t, 9), 0.0) for local_t in clamped_sample_times]
    values["jaw.clack_drive"].extend(clack_series)
    logger.debug(
        "Evaluated channel jaw.clack_drive for payload=%s %s",
        payload_id,
        _series_summary(clack_series),
    )
    logger.info(
        "Finished control function data generation for payload=%s speaker=%s",
        payload_id,
        speaker_id,
    )
    return {channel_name: tuple(series) for channel_name, series in values.items()}


def evaluate_render_range_channels(
    vocal_motor: VocalMotor,
    render_range: SpeakerRenderRange,
    sample_times: tuple[float, ...],
) -> dict[str, tuple[float, ...]]:
    return _evaluate_channels(
        payload_id=render_range.range_id,
        speaker_id=render_range.speaker_id,
        payload_duration=render_range.payload_duration,
        render_duration=render_range.duration,
        payload_offset=render_range.payload_offset,
        channels=render_range.channels,
        context=vocal_motor.expression_context,
        sample_times=sample_times,
    )


def evaluate_chunk_channels(
    vocal_motor: VocalMotor,
    chunk: VocalMotorChunk,
    sample_times: tuple[float, ...],
) -> dict[str, tuple[float, ...]]:
    return _evaluate_channels(
        payload_id=chunk.id,
        speaker_id=chunk.speaker,
        payload_duration=chunk.duration,
        render_duration=chunk.duration,
        payload_offset=0.0,
        channels=chunk.channels,
        context=vocal_motor.expression_context,
        sample_times=sample_times,
    )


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


def _resolve_inline_speaker(vocal_motor: VocalMotor, speaker_id: str) -> Speaker | None:
    if not isinstance(vocal_motor.speakers, dict):
        return None
    speaker = vocal_motor.speakers.get(speaker_id)
    return speaker if isinstance(speaker, Speaker) else None


def _range_clack_events(render_range: SpeakerRenderRange) -> tuple[ClackRenderEvent, ...]:
    range_clacks: list[ClackRenderEvent] = []
    window_start = render_range.payload_offset
    window_end = render_range.payload_offset + render_range.duration
    chunk_id = render_range.chunk_id or render_range.range_id
    for clack in render_range.channels.jaw.clacks:
        if not (window_start <= clack.t <= window_end):
            continue
        local_t = clack.t - window_start
        range_clacks.append(
            ClackRenderEvent(
                speaker_id=render_range.speaker_id,
                chunk_id=chunk_id,
                absolute_t=render_range.start + local_t,
                local_t=local_t,
                closure_drive=clack.closure_drive,
            )
        )
    return tuple(range_clacks)


class SpeechBackend(ABC):
    name = "speech-backend"

    def __init__(self, *, time_step: float) -> None:
        if time_step <= 0:
            logger.critical("Backend initialized with invalid time_step=%s", time_step)
            raise ValueError("time_step must be positive")
        self.time_step = float(time_step)
        logger.debug("Initialized backend %s with time_step=%s", self.name, self.time_step)

    def _range_from_chunk(
        self,
        chunk: VocalMotorChunk,
        *,
        start: float,
        end: float,
    ) -> SpeakerRenderRange:
        return SpeakerRenderRange(
            range_id=chunk.id,
            kind=_chunk_range_kind(chunk),
            speaker_id=chunk.speaker,
            start=start,
            end=end,
            duration=end - start,
            chunk_id=chunk.id,
            payload_duration=chunk.duration,
            payload_offset=start - chunk.start,
            channels=chunk.channels,
            breaths=tuple(chunk.breaths),
            annotations=_chunk_range_annotations(chunk),
        )

    def _synthetic_gap_range(
        self,
        *,
        speaker_id: str,
        start: float,
        end: float,
        gap_index: int,
    ) -> SpeakerRenderRange:
        return SpeakerRenderRange(
            range_id=f"gap_{speaker_id}_{gap_index}",
            kind="gap",
            speaker_id=speaker_id,
            start=start,
            end=end,
            duration=end - start,
            chunk_id=None,
            payload_duration=end - start,
            payload_offset=0.0,
            channels=_neutral_gap_channels(),
            breaths=(),
            annotations={"synthetic_gap": True},
        )

    def plan_speaker_render(
        self,
        vocal_motor: VocalMotor,
        speaker_id: str,
        *,
        start_chunk_id: str | None = None,
        end_chunk_id: str | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
    ) -> SpeakerRenderPlan:
        chunks = _speaker_chunks(vocal_motor, speaker_id)
        if not chunks:
            logger.error("Requested speaker plan for missing speaker=%s", speaker_id)
            raise ValueError(f"speaker '{speaker_id}' has no chunks in vocal motor")
        chunks, window_start, window_end = _select_speaker_window(
            chunks,
            start_chunk_id=start_chunk_id,
            end_chunk_id=end_chunk_id,
            start_time=start_time,
            end_time=end_time,
        )

        speaker = _resolve_inline_speaker(vocal_motor, speaker_id)
        next_due_abs = None
        if speaker is not None and speaker.breath_profile is not None:
            next_due_abs = window_start + speaker.breath_profile.cadence_s

        planned_ranges: list[SpeakerRenderRange] = []
        gap_index = 0
        cursor = window_start
        for chunk in chunks:
            clipped_start = max(window_start, chunk.start)
            clipped_end = min(window_end, chunk.start + chunk.duration)
            if clipped_end <= clipped_start:
                continue
            if clipped_start > cursor:
                gap_index += 1
                gap_range = self._synthetic_gap_range(
                    speaker_id=speaker_id,
                    start=cursor,
                    end=clipped_start,
                    gap_index=gap_index,
                )
                directives, next_due_abs = _normalize_range_respiration(gap_range, speaker, next_due_abs)
                planned_ranges.append(replace(gap_range, respiration=directives))
            render_range = self._range_from_chunk(chunk, start=clipped_start, end=clipped_end)
            directives, next_due_abs = _normalize_range_respiration(render_range, speaker, next_due_abs)
            planned_ranges.append(replace(render_range, respiration=directives))
            cursor = clipped_end

        if cursor < window_end:
            gap_index += 1
            gap_range = self._synthetic_gap_range(
                speaker_id=speaker_id,
                start=cursor,
                end=window_end,
                gap_index=gap_index,
            )
            directives, next_due_abs = _normalize_range_respiration(gap_range, speaker, next_due_abs)
            planned_ranges.append(replace(gap_range, respiration=directives))

        return SpeakerRenderPlan(
            speaker_id=speaker_id,
            window_start=window_start,
            window_end=window_end,
            ranges=tuple(planned_ranges),
        )

    def _render_range_controls(
        self,
        vocal_motor: VocalMotor,
        render_range: SpeakerRenderRange,
        *,
        sample_times: tuple[float, ...] | None = None,
    ) -> ChunkRenderResult:
        local_times = sample_times or uniform_sample_times(render_range.duration, self.time_step)
        channels = evaluate_render_range_channels(vocal_motor, render_range, local_times)
        clacks = _range_clack_events(render_range)
        return ChunkRenderResult(
            backend_name=self.name,
            speaker_id=render_range.speaker_id,
            chunk_id=render_range.chunk_id or render_range.range_id,
            start=render_range.start,
            duration=render_range.duration,
            time_step=self.time_step,
            sample_times=local_times,
            channels=channels,
            clacks=clacks,
            extra={
                "range_id": render_range.range_id,
                "range_kind": render_range.kind,
                "range_annotations": render_range.annotations,
                "respiration": [directive.annotations for directive in render_range.respiration],
            },
        )

    @abstractmethod
    def _render_speaker_plan_audio(
        self,
        vocal_motor: VocalMotor,
        plan: SpeakerRenderPlan,
        *,
        sample_rate: int = 16000,
        output_wav_path: str | Path | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> SpeakerAudioRenderResult:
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
        plan = self.plan_speaker_render(
            vocal_motor,
            speaker_id,
            start_chunk_id=start_chunk_id,
            end_chunk_id=end_chunk_id,
            start_time=start_time,
            end_time=end_time,
        )

        logger.info("Rendering speaker control timeline for speaker=%s ranges=%d", speaker_id, len(plan.ranges))
        emit_progress(
            progress_callback,
            task_id=f"render-controls:{speaker_id}",
            stage="render-controls",
            percent=0.0,
            absolute=f"0/{len(plan.ranges)} ranges",
            detail=speaker_id,
        )
        rendered_chunks = tuple(self._render_range_controls(vocal_motor, render_range) for render_range in plan.ranges)
        emit_progress(
            progress_callback,
            task_id=f"render-controls:{speaker_id}",
            stage="render-controls",
            percent=100.0,
            absolute=f"{len(plan.ranges)}/{len(plan.ranges)} ranges",
            detail=speaker_id,
        )
        duration = plan.window_end - plan.window_start
        sample_times = uniform_sample_times(duration, self.time_step)
        channel_samples = {channel_name: [0.0] * len(sample_times) for channel_name in CHANNEL_NAMES}

        clack_events: list[ClackRenderEvent] = []
        for render in rendered_chunks:
            clack_events.extend(
                clack for clack in render.clacks if plan.window_start <= clack.absolute_t <= plan.window_end
            )
            for local_index, local_t in enumerate(render.sample_times):
                absolute_t = min(plan.window_end, render.start + local_t)
                if absolute_t < plan.window_start:
                    continue
                absolute_index = min(
                    len(sample_times) - 1,
                    int(round((absolute_t - plan.window_start) / self.time_step)),
                )
                for channel_name, series in render.channels.items():
                    channel_samples[channel_name][absolute_index] = series[local_index]

        return SpeakerRenderResult(
            backend_name=self.name,
            speaker_id=speaker_id,
            start=plan.window_start,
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
        plan = self.plan_speaker_render(
            vocal_motor,
            speaker_id,
            start_chunk_id=start_chunk_id,
            end_chunk_id=end_chunk_id,
            start_time=start_time,
            end_time=end_time,
        )
        return self._render_speaker_plan_audio(
            vocal_motor,
            plan,
            sample_rate=sample_rate,
            output_wav_path=output_wav_path,
            progress_callback=progress_callback,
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
