from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from src.core.speech_models import Signal, VocalMotor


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
)

STUB_SIGNAL_PERIODS = {
    "respiration.air_sac_pressure_drive": 0.42,
    "respiration.expiratory_drive": 0.36,
    "respiration.inspiratory_brake": 0.58,
    "syrinx_left.labial_tension": 0.12,
    "syrinx_left.medial_adduction": 0.18,
    "syrinx_left.lateral_abduction": 0.24,
    "syrinx_right.labial_tension": 0.13,
    "syrinx_right.medial_adduction": 0.19,
    "syrinx_right.lateral_abduction": 0.25,
    "upper_tract.laryngeal_aperture": 0.31,
    "tongue.protraction": 0.47,
    "tongue.retraction": 0.49,
    "tongue.elevation": 0.41,
    "tongue.depression": 0.45,
    "tongue.arching": 0.38,
    "tongue.tip_constriction": 0.34,
    "jaw.position": 0.62,
}

STUB_SIGNAL_AMPLITUDES = {
    "respiration.air_sac_pressure_drive": 0.08,
    "respiration.expiratory_drive": 0.10,
    "respiration.inspiratory_brake": 0.06,
    "syrinx_left.labial_tension": 0.14,
    "syrinx_left.medial_adduction": 0.10,
    "syrinx_left.lateral_abduction": 0.08,
    "syrinx_right.labial_tension": 0.14,
    "syrinx_right.medial_adduction": 0.10,
    "syrinx_right.lateral_abduction": 0.08,
    "upper_tract.laryngeal_aperture": 0.09,
    "tongue.protraction": 0.07,
    "tongue.retraction": 0.07,
    "tongue.elevation": 0.08,
    "tongue.depression": 0.06,
    "tongue.arching": 0.08,
    "tongue.tip_constriction": 0.07,
    "jaw.position": 0.10,
}


@dataclass(frozen=True)
class GeneratedStubControlSource:
    output_dir: Path
    source_path: Path


def _clip(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
    return max(minimum, min(maximum, value))


def _cpp_string_literal(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _signal_value(signal: Signal, vocal_motor: VocalMotor) -> float:
    try:
        return float(signal.evaluate(vocal_motor.expression_context, t=0.0))
    except Exception:
        return 0.5


def _channel_signals(chunk) -> tuple[Signal, ...]:
    return (
        chunk.channels.respiration.air_sac_pressure_drive,
        chunk.channels.respiration.expiratory_drive,
        chunk.channels.respiration.inspiratory_brake,
        chunk.channels.syrinx_left.labial_tension,
        chunk.channels.syrinx_left.medial_adduction,
        chunk.channels.syrinx_left.lateral_abduction,
        chunk.channels.syrinx_right.labial_tension,
        chunk.channels.syrinx_right.medial_adduction,
        chunk.channels.syrinx_right.lateral_abduction,
        chunk.channels.upper_tract.laryngeal_aperture,
        chunk.channels.tongue.protraction,
        chunk.channels.tongue.retraction,
        chunk.channels.tongue.elevation,
        chunk.channels.tongue.depression,
        chunk.channels.tongue.arching,
        chunk.channels.tongue.tip_constriction,
        chunk.channels.jaw.position,
    )


def _render_signal_spec(
    channel_name: str,
    signal: Signal,
    vocal_motor: VocalMotor,
    *,
    speaker_index: int,
    chunk_index: int,
    channel_index: int,
) -> str:
    base_value = _clip(_signal_value(signal, vocal_motor), 0.08, 0.92)
    target_amplitude = STUB_SIGNAL_AMPLITUDES[channel_name]
    amplitude = min(target_amplitude, base_value - 0.02, 0.98 - base_value)
    amplitude = max(0.02, amplitude)
    period_seconds = STUB_SIGNAL_PERIODS[channel_name]
    phase_seconds = ((speaker_index + 1) * 0.013) + ((chunk_index + 1) * 0.019) + ((channel_index + 1) * 0.007)
    return (
        f"{{{base_value:.6f}, {amplitude:.6f}, {period_seconds:.6f}, {phase_seconds:.6f}}}"
    )


def _render_chunk(chunk, vocal_motor: VocalMotor, *, chunk_index: int, speaker_index: int) -> str:
    signal_specs = []
    for channel_index, (channel_name, signal) in enumerate(zip(CHANNEL_NAMES, _channel_signals(chunk), strict=True)):
        signal_specs.append(
            _render_signal_spec(
                channel_name,
                signal,
                vocal_motor,
                speaker_index=speaker_index,
                chunk_index=chunk_index,
                channel_index=channel_index,
            )
        )
    clack_specs = [f"{{{clack.t:.6f}, {clack.closure_drive:.6f}}}" for clack in chunk.channels.jaw.clacks]
    joined_signal_specs = ",\n            ".join(signal_specs)
    joined_clack_specs = ", ".join(clack_specs)
    clack_block = "{}" if not clack_specs else "{ " + joined_clack_specs + " }"
    return (
        "    {\n"
        f"        {_cpp_string_literal(chunk.speaker)},\n"
        f"        {_cpp_string_literal(chunk.id)},\n"
        f"        {chunk.start:.6f},\n"
        f"        {chunk.duration:.6f},\n"
        "        {{\n"
        f"            {joined_signal_specs}\n"
        "        }},\n"
        f"        {clack_block}\n"
        "    }"
    )


def render_stub_control_cpp(vocal_motor: VocalMotor) -> str:
    speaker_order: dict[str, int] = {}
    rendered_chunks: list[str] = []
    for chunk_index, chunk in enumerate(vocal_motor.chunks):
        speaker_index = speaker_order.setdefault(chunk.speaker, len(speaker_order))
        rendered_chunks.append(
            _render_chunk(
                chunk,
                vocal_motor,
                chunk_index=chunk_index,
                speaker_index=speaker_index,
            )
        )

    channel_names_cpp = ",\n    ".join(_cpp_string_literal(name) for name in CHANNEL_NAMES)
    chunks_cpp = ",\n".join(rendered_chunks)
    return (
        '#include "fsv_stub_simulator.hpp"\n\n'
        "namespace fsv {\n\n"
        "const std::array<const char*, kChannelCount> kChannelNames = {{\n"
        f"    {channel_names_cpp}\n"
        "}};\n\n"
        "const std::vector<ChunkSpec> kStubChunks = {\n"
        f"{chunks_cpp}\n"
        "};\n\n"
        "}  // namespace fsv\n"
    )


def write_stub_control_cpp(
    vocal_motor: VocalMotor,
    output_dir: str | Path,
    *,
    source_name: str = "generated_stub_controls.cpp",
) -> GeneratedStubControlSource:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    source_path = output_path / source_name
    source_path.write_text(render_stub_control_cpp(vocal_motor), encoding="utf-8")
    return GeneratedStubControlSource(output_dir=output_path, source_path=source_path)
