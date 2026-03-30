from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
import wave

from src.core.speech_models import Signal, VocalMotor, VocalMotorChunk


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
        raise ValueError("time_step must be positive")
    if duration < 0:
        raise ValueError("duration must be non-negative")
    if duration == 0:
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

    for sample_t in sample_times:
        local_t = max(0.0, min(chunk.duration, sample_t))
        for channel_name, signal in signal_map.items():
            values[channel_name].append(signal.evaluate(context, t=local_t))
        values["jaw.clack_drive"].append(clack_by_time.get(local_t, 0.0))

    return {channel_name: tuple(series) for channel_name, series in values.items()}


def _mix_samples(length: int, segments: list[tuple[int, tuple[float, ...]]]) -> tuple[float, ...]:
    mixed = [0.0] * length
    for start_index, samples in segments:
        for offset, value in enumerate(samples):
            target = start_index + offset
            if 0 <= target < length:
                mixed[target] += float(value)
    return tuple(mixed)


def _write_wav(samples: tuple[float, ...], sample_rate: int, wav_path: Path) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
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


class SpeechBackend(ABC):
    name = "speech-backend"

    def __init__(self, *, time_step: float) -> None:
        if time_step <= 0:
            raise ValueError("time_step must be positive")
        self.time_step = float(time_step)

    @abstractmethod
    def render_chunk(
        self,
        vocal_motor: VocalMotor,
        chunk: VocalMotorChunk,
        *,
        sample_times: tuple[float, ...] | None = None,
    ) -> ChunkRenderResult:
        raise NotImplementedError

    @abstractmethod
    def render_chunk_audio(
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
    ) -> SpeakerRenderResult:
        chunks = tuple(chunk for chunk in sorted(vocal_motor.chunks, key=lambda item: item.start) if chunk.speaker == speaker_id)
        if not chunks:
            raise ValueError(f"speaker '{speaker_id}' has no chunks in vocal motor")

        rendered_chunks = tuple(self.render_chunk(vocal_motor, chunk) for chunk in chunks)
        absolute_end = max(chunk.start + chunk.duration for chunk in chunks)
        sample_times = uniform_sample_times(absolute_end, self.time_step)
        channel_samples = {channel_name: [0.0] * len(sample_times) for channel_name in CHANNEL_NAMES}

        clack_events: list[ClackRenderEvent] = []
        for render in rendered_chunks:
            clack_events.extend(render.clacks)
            for local_index, local_t in enumerate(render.sample_times):
                absolute_t = min(absolute_end, render.start + local_t)
                absolute_index = min(len(sample_times) - 1, int(round(absolute_t / self.time_step)))
                for channel_name, series in render.channels.items():
                    channel_samples[channel_name][absolute_index] = series[local_index]

        return SpeakerRenderResult(
            backend_name=self.name,
            speaker_id=speaker_id,
            time_step=self.time_step,
            sample_times=sample_times,
            channels={channel_name: tuple(series) for channel_name, series in channel_samples.items()},
            clacks=tuple(sorted(clack_events, key=lambda item: item.absolute_t)),
            chunks=rendered_chunks,
        )

    def render_document(self, vocal_motor: VocalMotor) -> DocumentRenderResult:
        speaker_ids = tuple(dict.fromkeys(chunk.speaker for chunk in vocal_motor.chunks))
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
    ) -> SpeakerAudioRenderResult:
        chunks = tuple(
            chunk
            for chunk in sorted(vocal_motor.chunks, key=lambda item: item.start)
            if chunk.speaker == speaker_id
        )
        if not chunks:
            raise ValueError(f"speaker '{speaker_id}' has no chunks in vocal motor")

        rendered_chunks = tuple(
            self.render_chunk_audio(vocal_motor, chunk, sample_rate=sample_rate)
            for chunk in chunks
        )
        total_duration = max(chunk.start + chunk.duration for chunk in chunks)
        total_length = max(1, int(round(total_duration * sample_rate)))
        samples = _mix_samples(
            total_length,
            [
                (int(round(chunk.start * sample_rate)), render.samples)
                for chunk, render in zip(chunks, rendered_chunks, strict=True)
            ],
        )
        wav_path = Path(output_wav_path) if output_wav_path is not None else None
        if wav_path is not None:
            _write_wav(samples, sample_rate, wav_path)

        return SpeakerAudioRenderResult(
            backend_name=self.name,
            speaker_id=speaker_id,
            sample_rate=sample_rate,
            samples=samples,
            clacks=tuple(
                sorted(
                    [clack for render in rendered_chunks for clack in render.clacks],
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
    ) -> DocumentAudioRenderResult:
        speaker_ids = tuple(dict.fromkeys(chunk.speaker for chunk in vocal_motor.chunks))
        speakers = {
            speaker_id: self.render_speaker_audio(vocal_motor, speaker_id, sample_rate=sample_rate)
            for speaker_id in speaker_ids
        }
        total_length = max((len(render.samples) for render in speakers.values()), default=1)
        samples = _mix_samples(
            total_length,
            [(0, render.samples) for render in speakers.values()],
        )
        wav_path = Path(output_wav_path) if output_wav_path is not None else None
        if wav_path is not None:
            _write_wav(samples, sample_rate, wav_path)

        return DocumentAudioRenderResult(
            backend_name=self.name,
            sample_rate=sample_rate,
            speakers=speakers,
            samples=samples,
            wav_path=wav_path,
        )
