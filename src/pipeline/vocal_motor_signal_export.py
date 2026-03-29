from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import shutil
import subprocess
import tempfile
import wave

import sympy as sp

from src.core.speech_models import Signal, VocalMotor
from src.schemas.common import TIME_SYMBOL


SIGNAL_CHANNEL_NAMES = (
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

DEFAULT_SIGNAL_SAMPLE_RATE = 1000
FLAC_PACKED_LOGICAL_CHANNELS_PER_PHYSICAL = 3
FLAC_PACKED_BITS_PER_LOGICAL_CHANNEL = 8


@dataclass(frozen=True)
class SampledSpeakerSignals:
    speaker_id: str
    sample_rate: int
    duration_seconds: float
    frame_count: int
    channel_names: tuple[str, ...]
    channel_frames: dict[str, list[float]]


@dataclass(frozen=True)
class SpeakerSignalFlacArtifact:
    speaker_id: str
    sample_rate: int
    frame_count: int
    flac_path: Path
    channel_names: tuple[str, ...]
    physical_channel_count: int


def _signal_accessor_map(chunk) -> dict[str, Signal]:
    return {
        "respiration.air_sac_pressure_drive": chunk.channels.respiration.air_sac_pressure_drive,
        "respiration.expiratory_drive": chunk.channels.respiration.expiratory_drive,
        "respiration.inspiratory_brake": chunk.channels.respiration.inspiratory_brake,
        "syrinx_left.labial_tension": chunk.channels.syrinx_left.labial_tension,
        "syrinx_left.medial_adduction": chunk.channels.syrinx_left.medial_adduction,
        "syrinx_left.lateral_abduction": chunk.channels.syrinx_left.lateral_abduction,
        "syrinx_right.labial_tension": chunk.channels.syrinx_right.labial_tension,
        "syrinx_right.medial_adduction": chunk.channels.syrinx_right.medial_adduction,
        "syrinx_right.lateral_abduction": chunk.channels.syrinx_right.lateral_abduction,
        "upper_tract.laryngeal_aperture": chunk.channels.upper_tract.laryngeal_aperture,
        "tongue.protraction": chunk.channels.tongue.protraction,
        "tongue.retraction": chunk.channels.tongue.retraction,
        "tongue.elevation": chunk.channels.tongue.elevation,
        "tongue.depression": chunk.channels.tongue.depression,
        "tongue.arching": chunk.channels.tongue.arching,
        "tongue.tip_constriction": chunk.channels.tongue.tip_constriction,
        "jaw.position": chunk.channels.jaw.position,
    }


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _signal_callable(signal: Signal, context_schema):
    expr = signal.to_schema().to_sympy(context_schema)
    evaluator = sp.lambdify(
        TIME_SYMBOL,
        expr,
        modules=[
            {"Abs": abs, "Max": max, "Min": min},
            "math",
        ],
    )

    def evaluate(local_t: float) -> float:
        return float(evaluator(local_t))

    return evaluate


def _sanitize_filename_fragment(value: str) -> str:
    sanitized = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value)
    return sanitized or "speaker"


def _speaker_chunks(vocal_motor: VocalMotor, speaker_id: str):
    return [chunk for chunk in vocal_motor.chunks if chunk.speaker == speaker_id]


def sample_speaker_signals(
    vocal_motor: VocalMotor,
    speaker_id: str,
    *,
    sample_rate: int = DEFAULT_SIGNAL_SAMPLE_RATE,
) -> SampledSpeakerSignals:
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    chunks = sorted(_speaker_chunks(vocal_motor, speaker_id), key=lambda chunk: chunk.start)
    if not chunks:
        raise ValueError(f"speaker '{speaker_id}' has no chunks in vocal motor")

    duration_seconds = max(chunk.start + chunk.duration for chunk in chunks)
    frame_count = max(1, int(math.ceil(duration_seconds * sample_rate)))
    channel_frames = {
        channel_name: [0.0] * frame_count
        for channel_name in SIGNAL_CHANNEL_NAMES
    }

    context_schema = vocal_motor.expression_context.to_schema()
    for chunk in chunks:
        signal_map = _signal_accessor_map(chunk)
        signal_functions = {
            channel_name: _signal_callable(signal, context_schema)
            for channel_name, signal in signal_map.items()
        }
        start_frame = max(0, int(round(chunk.start * sample_rate)))
        end_frame = min(frame_count, int(math.ceil((chunk.start + chunk.duration) * sample_rate)))

        for frame_index in range(start_frame, end_frame):
            absolute_t = frame_index / sample_rate
            local_t = absolute_t - chunk.start
            if local_t < 0.0 or local_t > chunk.duration:
                continue
            for channel_name, signal_fn in signal_functions.items():
                channel_frames[channel_name][frame_index] = _clip01(
                    signal_fn(local_t)
                )

        for clack in chunk.channels.jaw.clacks:
            absolute_clack_t = chunk.start + clack.t
            clack_frame = int(round(absolute_clack_t * sample_rate))
            if 0 <= clack_frame < frame_count:
                channel_frames["jaw.clack_drive"][clack_frame] = max(
                    channel_frames["jaw.clack_drive"][clack_frame],
                    _clip01(clack.closure_drive),
                )

    return SampledSpeakerSignals(
        speaker_id=speaker_id,
        sample_rate=sample_rate,
        duration_seconds=duration_seconds,
        frame_count=frame_count,
        channel_names=SIGNAL_CHANNEL_NAMES,
        channel_frames=channel_frames,
    )


def _packed_channel_groups(channel_names: tuple[str, ...]) -> list[tuple[str, ...]]:
    groups: list[tuple[str, ...]] = []
    step = FLAC_PACKED_LOGICAL_CHANNELS_PER_PHYSICAL
    for start in range(0, len(channel_names), step):
        groups.append(channel_names[start:start + step])
    return groups


def _quantize_u8(value: float) -> int:
    return int(round(_clip01(value) * 255.0))


def _pack_triplet_to_signed_pcm24(values: tuple[float, ...]) -> int:
    packed = 0
    for shift, value in enumerate(values):
        packed |= (_quantize_u8(value) & 0xFF) << (shift * FLAC_PACKED_BITS_PER_LOGICAL_CHANNEL)
    return packed - (1 << 23)


def _signed_pcm24le_bytes(value: int) -> bytes:
    clamped = max(-(1 << 23), min((1 << 23) - 1, value))
    if clamped < 0:
        clamped += 1 << 24
    return bytes(
        (
            clamped & 0xFF,
            (clamped >> 8) & 0xFF,
            (clamped >> 16) & 0xFF,
        )
    )


def _write_multichannel_wav(sampled: SampledSpeakerSignals, wav_path: Path) -> int:
    ordered_frames = {
        channel_name: sampled.channel_frames[channel_name]
        for channel_name in sampled.channel_names
    }
    channel_groups = _packed_channel_groups(sampled.channel_names)
    interleaved = bytearray()

    for frame_index in range(sampled.frame_count):
        for group in channel_groups:
            packed = _pack_triplet_to_signed_pcm24(
                tuple(ordered_frames[channel_name][frame_index] for channel_name in group)
            )
            interleaved.extend(_signed_pcm24le_bytes(packed))

    with wave.open(str(wav_path), "wb") as handle:
        handle.setnchannels(len(channel_groups))
        handle.setsampwidth(3)
        handle.setframerate(sampled.sample_rate)
        handle.writeframes(bytes(interleaved))

    return len(channel_groups)


def _ffmpeg_binary() -> str:
    resolved = shutil.which("ffmpeg")
    if not resolved:
        raise FileNotFoundError("ffmpeg is required to encode FLAC output")
    return resolved


def export_speaker_signals_to_flac(
    vocal_motor: VocalMotor,
    speaker_id: str,
    output_dir: str | Path,
    *,
    sample_rate: int = DEFAULT_SIGNAL_SAMPLE_RATE,
) -> SpeakerSignalFlacArtifact:
    sampled = sample_speaker_signals(vocal_motor, speaker_id, sample_rate=sample_rate)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    flac_path = output_path / f"{_sanitize_filename_fragment(speaker_id)}_{sample_rate}hz.flac"

    with tempfile.NamedTemporaryFile(
        suffix=".wav",
        prefix=f"{_sanitize_filename_fragment(speaker_id)}_",
        dir=output_path,
        delete=False,
    ) as temp_wav:
        temp_wav_path = Path(temp_wav.name)

    try:
        physical_channel_count = _write_multichannel_wav(sampled, temp_wav_path)
        subprocess.run(
            [
                _ffmpeg_binary(),
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(temp_wav_path),
                "-c:a",
                "flac",
                "-compression_level",
                "8",
                "-metadata",
                "fsv_format=fithsavic-vocal-motor-signal-file-v1",
                "-metadata",
                f"speaker_id={speaker_id}",
                "-metadata",
                f"fsv_channel_names={','.join(sampled.channel_names)}",
                "-metadata",
                "fsv_channel_encoding=packed_u8x3_in_s24le",
                "-metadata",
                f"fsv_physical_channels={physical_channel_count}",
                str(flac_path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    finally:
        temp_wav_path.unlink(missing_ok=True)

    return SpeakerSignalFlacArtifact(
        speaker_id=speaker_id,
        sample_rate=sampled.sample_rate,
        frame_count=sampled.frame_count,
        flac_path=flac_path,
        channel_names=sampled.channel_names,
        physical_channel_count=physical_channel_count,
    )


def export_vocal_motor_to_speaker_flac(
    vocal_motor: VocalMotor,
    output_dir: str | Path,
    *,
    sample_rate: int = DEFAULT_SIGNAL_SAMPLE_RATE,
) -> list[SpeakerSignalFlacArtifact]:
    speaker_ids = sorted({chunk.speaker for chunk in vocal_motor.chunks})
    return [
        export_speaker_signals_to_flac(
            vocal_motor,
            speaker_id,
            output_dir,
            sample_rate=sample_rate,
        )
        for speaker_id in speaker_ids
    ]
