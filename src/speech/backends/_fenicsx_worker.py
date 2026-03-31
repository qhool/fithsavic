from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
import sys
import time
import wave

import numpy as np
from dolfinx import fem, mesh
from mpi4py import MPI
import ufl

from src.logging_utils import get_logger
from src.speech.backends.acoustic_signal import (
    AmplifierOrganSettings,
    ClackSynthesisSettings,
    NORMALIZED_AUDIO_PEAK,
    apply_resonator,
    base_syrinx_frequencies,
    radiated_audio_from_pressure,
    synthesize_clack_burst,
)

try:
    from dolfinx.fem import petsc as fem_petsc
except ImportError:
    fem_petsc = None


logger = get_logger(__name__)
TENSION_TO_FREQUENCY_EXPONENT = 2.4
WORKER_PROGRESS_INTERVAL_S = 0.5
PROGRESS_PREFIX = "PROGRESS"


def _assemble_matrix(form):
    if hasattr(fem, "petsc"):
        return fem.petsc.assemble_matrix(form)
    if fem_petsc is not None:
        return fem_petsc.assemble_matrix(form)
    if hasattr(fem, "assemble_matrix"):
        return fem.assemble_matrix(form)
    raise AttributeError("dolfinx.fem does not expose an assemble_matrix API compatible with this worker")


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _colored_noise(length: int, amplitudes: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    white = rng.uniform(-1.0, 1.0, length).astype(np.float64)
    filtered = np.zeros(length, dtype=np.float64)
    state = 0.0
    for index, value in enumerate(white):
        state = 0.82 * state + 0.18 * float(value)
        filtered[index] = float(value) - state
    return filtered * amplitudes


def _lowpass(signal: np.ndarray, alpha: float) -> np.ndarray:
    output = np.zeros(len(signal), dtype=np.float64)
    state = 0.0
    for index, value in enumerate(signal):
        state = ((1.0 - alpha) * state) + (alpha * float(value))
        output[index] = state
    return output


def _highpass(signal: np.ndarray, alpha: float) -> np.ndarray:
    return signal - _lowpass(signal, alpha)


@dataclass(frozen=True)
class SpeakerClackRenderSettings:
    synthesis: ClackSynthesisSettings


@dataclass(frozen=True)
class SpeakerAcousticProfile:
    tract_length_scale: float = 1.0
    wave_speed_scale: float = 1.0
    damping_scale: float = 1.0
    source_gain_scale: float = 1.0
    source_position_ratio: float | None = None
    readout_position_ratio: float | None = None
    amplifier_organ: AmplifierOrganSettings | None = None


def _build_clack_signal(
    length: int,
    sample_rate: int,
    clacks: list[dict[str, float]],
    settings: SpeakerClackRenderSettings,
    seed: int,
) -> np.ndarray:
    signal = np.zeros(length, dtype=np.float64)
    for index, clack in enumerate(clacks):
        closure = float(clack["closure_drive"])
        start_index = max(0, min(length - 1, int(round(float(clack["local_t"]) * sample_rate))))
        burst = synthesize_clack_burst(
            sample_rate=sample_rate,
            closure_drive=closure,
            seed=seed + index,
            settings=settings.synthesis,
        )
        end_index = min(length, start_index + len(burst))
        signal[start_index:end_index] += burst[: end_index - start_index]
    return signal


def _build_breath_signal(
    length: int,
    sample_rate: int,
    breaths: list[dict[str, float]],
    *,
    seed: int,
) -> np.ndarray:
    signal = np.zeros(length, dtype=np.float64)
    if not breaths:
        return signal

    rng = np.random.default_rng(seed)
    for breath in breaths:
        start_index = max(0, min(length - 1, int(round(float(breath["start"]) * sample_rate))))
        breath_length = max(1, int(round(float(breath["duration"]) * sample_rate)))
        end_index = min(length, start_index + breath_length)
        if end_index <= start_index:
            continue

        local_length = end_index - start_index
        drive = float(breath.get("drive", 0.0))
        nasal_fraction = float(breath.get("nasal_fraction", 0.35))
        envelope = np.sin(np.linspace(0.0, math.pi, local_length, endpoint=True)) ** 2
        white = rng.uniform(-1.0, 1.0, local_length).astype(np.float64)
        mouth_noise = _highpass(white, 0.14)
        nose_noise = _lowpass(white, 0.08)
        mixed = ((1.0 - nasal_fraction) * mouth_noise) + (0.55 * nasal_fraction * nose_noise)
        signal[start_index:end_index] += drive * envelope * mixed
    return signal


def _speaker_scales(
    payload: dict[str, object],
) -> tuple[float, SpeakerClackRenderSettings, SpeakerAcousticProfile]:
    speaker = payload.get("speaker")
    if not isinstance(speaker, dict):
        return (
            1.0,
            SpeakerClackRenderSettings(synthesis=ClackSynthesisSettings()),
            SpeakerAcousticProfile(),
        )
    whistle = speaker.get("whistle_timbre")
    clack_profile = speaker.get("clack_profile")
    clack_timbre = speaker.get("clack_timbre")
    whistle_gain = 1.0
    clack_gain = 1.0
    hard_hardness = 1.0
    soft_width_ms = 12.0
    hard_width_ms = 8.0
    soft_damping_scale = 1.0
    hard_damping_scale = 0.85
    acoustic_profile = SpeakerAcousticProfile()
    if isinstance(whistle, dict):
        vibrato_cents = float(whistle.get("vibrato_cents") or 0.0)
        whistle_gain += min(0.25, max(0.0, vibrato_cents) / 400.0)
    if isinstance(clack_timbre, dict) and clack_timbre.get("gain_db") is not None:
        clack_gain = 10.0 ** (float(clack_timbre["gain_db"]) / 20.0)
    if isinstance(clack_profile, dict):
        soft = clack_profile.get("soft")
        hard = clack_profile.get("hard")
        if isinstance(soft, dict):
            if soft.get("contact_width_ms") is not None:
                soft_width_ms = float(soft["contact_width_ms"])
            if soft.get("damping_scale") is not None:
                soft_damping_scale = float(soft["damping_scale"])
        if isinstance(hard, dict):
            hard_hardness = float(hard.get("hardness_scale") or 1.0)
            if hard.get("contact_width_ms") is not None:
                hard_width_ms = float(hard["contact_width_ms"])
            if hard.get("damping_scale") is not None:
                hard_damping_scale = float(hard["damping_scale"])
    acoustic = speaker.get("acoustic_profile")
    if isinstance(acoustic, dict):
        tract_length_scale = float(acoustic.get("tract_length_scale") or 1.0)
        wave_speed_scale = float(acoustic.get("wave_speed_scale") or 1.0)
        damping_scale = float(acoustic.get("damping_scale") or 1.0)
        source_gain_scale = 10.0 ** (float(acoustic.get("source_gain_db") or 0.0) / 20.0)
        source_position_ratio = acoustic.get("source_position_ratio")
        readout_position_ratio = acoustic.get("readout_position_ratio")
        amplifier_organ = acoustic.get("amplifier_organ")
        organ_settings = None
        if isinstance(amplifier_organ, dict):
            organ_settings = AmplifierOrganSettings(
                resonance_hz=float(amplifier_organ["resonance_hz"]),
                bandwidth_hz=float(amplifier_organ.get("bandwidth_hz") or 140.0),
                gain_db=float(amplifier_organ.get("gain_db") or 0.0),
                mix=float(amplifier_organ.get("mix") or 1.0),
            )
        acoustic_profile = SpeakerAcousticProfile(
            tract_length_scale=max(1e-6, tract_length_scale),
            wave_speed_scale=max(1e-6, wave_speed_scale),
            damping_scale=max(1e-6, damping_scale),
            source_gain_scale=max(1e-6, source_gain_scale),
            source_position_ratio=None if source_position_ratio is None else float(source_position_ratio),
            readout_position_ratio=None if readout_position_ratio is None else float(readout_position_ratio),
            amplifier_organ=organ_settings,
        )
    return whistle_gain, SpeakerClackRenderSettings(
        synthesis=ClackSynthesisSettings(
            gain=clack_gain,
            hardness_scale=hard_hardness,
            soft_width_ms=soft_width_ms,
            hard_width_ms=hard_width_ms,
            soft_damping_scale=soft_damping_scale,
            hard_damping_scale=hard_damping_scale,
        )
    ), acoustic_profile


def _build_source_signal(
    payload: dict[str, object],
) -> tuple[np.ndarray, dict[str, float], SpeakerAcousticProfile]:
    sample_rate = int(payload["sample_rate"])
    channels = {
        name: np.array(series, dtype=np.float64)
        for name, series in payload["channels"].items()
    }
    length = len(next(iter(channels.values())))
    dt = 1.0 / sample_rate

    whistle_gain, clack_settings, acoustic_profile = _speaker_scales(payload)
    speaker_payload = payload.get("speaker")
    base_register_midi = None
    if isinstance(speaker_payload, dict) and speaker_payload.get("base_register_midi") is not None:
        base_register_midi = int(speaker_payload["base_register_midi"])
    left_reference_hz, right_reference_hz = base_syrinx_frequencies(base_register_midi)

    pressure_norm = np.clip(
        0.95 * channels["respiration.air_sac_pressure_drive"]
        + 0.65 * channels["respiration.expiratory_drive"]
        - 0.55 * channels["respiration.inspiratory_brake"],
        0.0,
        1.5,
    )

    gates = []
    phases = []
    tone = np.zeros(length, dtype=np.float64)
    tone_diagnostics: dict[str, float] = {}

    for side_name, tension_name, adduction_name, abduction_name, reference_hz in (
        (
            "left",
            "syrinx_left.labial_tension",
            "syrinx_left.medial_adduction",
            "syrinx_left.lateral_abduction",
            left_reference_hz,
        ),
        (
            "right",
            "syrinx_right.labial_tension",
            "syrinx_right.medial_adduction",
            "syrinx_right.lateral_abduction",
            right_reference_hz,
        ),
    ):
        gate = _sigmoid(
            5.2 * channels[adduction_name]
            - 4.0 * channels[abduction_name]
            + 1.8 * pressure_norm
            - 2.6
        )
        frequency = reference_hz * np.exp(TENSION_TO_FREQUENCY_EXPONENT * (channels[tension_name] - 0.5))
        phase = np.cumsum(2.0 * math.pi * frequency * dt)
        amplitude = whistle_gain * 0.35 * pressure_norm * gate
        tone += amplitude * np.sin(phase)
        gates.append(gate)
        phases.append(phase)
        tone_diagnostics[f"{side_name}_mean_hz"] = float(np.mean(frequency))
        tone_diagnostics[f"{side_name}_max_gate"] = float(np.max(gate))

    mean_abduction = 0.5 * (
        channels["syrinx_left.lateral_abduction"] + channels["syrinx_right.lateral_abduction"]
    )
    noise_gate = _sigmoid(
        3.4 * mean_abduction
        + 2.4 * channels["upper_tract.laryngeal_aperture"]
        + 1.0 * pressure_norm
        - 2.4
    )
    noise_amplitude = 0.18 * pressure_norm * noise_gate
    noise = _colored_noise(length, noise_amplitude, seed=int(payload["seed"]))

    clacks = payload.get("clacks", [])
    if not isinstance(clacks, list):
        raise ValueError("clacks must be a list")
    clack_signal = _build_clack_signal(
        length,
        sample_rate,
        clacks,
        clack_settings,
        seed=int(payload["seed"]) ^ 0x5A17,
    )
    breaths = payload.get("breaths", [])
    if not isinstance(breaths, list):
        raise ValueError("breaths must be a list")
    breath_signal = _build_breath_signal(
        length,
        sample_rate,
        breaths,
        seed=int(payload["seed"]) ^ 0x0BEEA7,
    )

    source = tone + noise + clack_signal + breath_signal
    return source, {
        "pressure_mean": float(np.mean(pressure_norm)),
        "pressure_peak": float(np.max(pressure_norm)),
        "noise_peak": float(np.max(np.abs(noise))),
        "clack_peak": float(np.max(np.abs(clack_signal))) if len(clack_signal) else 0.0,
        "breath_peak": float(np.max(np.abs(breath_signal))) if len(breath_signal) else 0.0,
        "breath_count": float(len(breaths)),
        "left_reference_hz": float(left_reference_hz),
        "right_reference_hz": float(right_reference_hz),
        "tension_to_frequency_exponent": float(TENSION_TO_FREQUENCY_EXPONENT),
        "tract_length_scale": float(acoustic_profile.tract_length_scale),
        "damping_scale": float(acoustic_profile.damping_scale),
        "source_gain_scale": float(acoustic_profile.source_gain_scale),
        **tone_diagnostics,
    }, acoustic_profile


def _assemble_matrices(num_cells: int, tract_length_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    domain = mesh.create_interval(MPI.COMM_SELF, num_cells, [0.0, tract_length_m])
    space = fem.functionspace(domain, ("Lagrange", 1))
    trial = ufl.TrialFunction(space)
    test = ufl.TestFunction(space)

    mass = _assemble_matrix(fem.form(trial * test * ufl.dx))
    mass.assemble()
    stiffness = _assemble_matrix(fem.form(ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx))
    stiffness.assemble()

    mass_dense = mass.convert("dense")
    stiffness_dense = stiffness.convert("dense")
    dof_x = space.tabulate_dof_coordinates()[:, 0].copy()
    return mass_dense.getDenseArray().copy(), stiffness_dense.getDenseArray().copy(), dof_x


def _emit_progress(
    *,
    percent: float,
    absolute: str,
    detail: str,
) -> None:
    print(
        f"{PROGRESS_PREFIX}|{max(0.0, min(100.0, float(percent))):.6f}|{absolute}|{detail}",
        flush=True,
    )


def _simulate_pressure(
    payload: dict[str, object],
) -> tuple[np.ndarray, dict[str, float]]:
    logger.info(
        "Worker simulating chunk=%s speaker=%s sample_rate=%s",
        payload.get("chunk_id"),
        payload.get("speaker_id"),
        payload.get("sample_rate"),
    )
    settings = payload["settings"]
    sample_rate = int(payload["sample_rate"])
    dt = 1.0 / sample_rate
    source, source_metrics, acoustic_profile = _build_source_signal(payload)

    tract_length_m = float(settings["tract_length_m"])
    num_cells = int(settings["num_cells"])
    wave_speed = float(settings["wave_speed_m_per_s"])
    damping_base = float(settings["base_damping"])
    damping_aperture = float(settings["aperture_damping_scale"])
    damping_constriction = float(settings["constriction_damping_scale"])
    source_position_ratio = float(settings["source_position_ratio"])
    readout_position_ratio = float(settings["readout_position_ratio"])
    source_gain = float(settings["source_gain"])

    tract_length_m *= acoustic_profile.tract_length_scale
    wave_speed *= acoustic_profile.wave_speed_scale
    source_gain *= acoustic_profile.source_gain_scale
    if acoustic_profile.source_position_ratio is not None:
        source_position_ratio = acoustic_profile.source_position_ratio
    if acoustic_profile.readout_position_ratio is not None:
        readout_position_ratio = acoustic_profile.readout_position_ratio

    mass, stiffness, dof_x = _assemble_matrices(num_cells, tract_length_m)
    aperture = np.array(payload["channels"]["upper_tract.laryngeal_aperture"], dtype=np.float64)
    tongue_series = np.mean(
        np.stack(
            [
                np.array(payload["channels"][name], dtype=np.float64)
                for name in (
                    "tongue.protraction",
                    "tongue.retraction",
                    "tongue.elevation",
                    "tongue.depression",
                    "tongue.arching",
                    "tongue.tip_constriction",
                )
            ]
        ),
        axis=0,
    )
    jaw_series = np.array(payload["channels"]["jaw.position"], dtype=np.float64)
    mean_aperture = float(np.mean(aperture))
    mean_constriction = float(np.mean(0.45 * tongue_series + 0.55 * (1.0 - jaw_series)))
    damping = acoustic_profile.damping_scale * (
        damping_base + damping_aperture * (1.0 - mean_aperture) + damping_constriction * mean_constriction
    )

    source_center = tract_length_m * source_position_ratio
    readout_center = tract_length_m * readout_position_ratio
    source_width = max(tract_length_m / max(8.0, num_cells / 2.0), tract_length_m * 0.04)
    readout_width = max(tract_length_m / max(8.0, num_cells / 3.0), tract_length_m * 0.03)
    source_shape = np.exp(-((dof_x - source_center) / source_width) ** 2)
    readout_shape = np.exp(-((dof_x - readout_center) / readout_width) ** 2)
    source_vector = source_gain * (mass @ source_shape)
    readout_shape /= max(np.sum(readout_shape), 1e-9)

    system = (mass / (dt * dt)) + (damping * mass / dt) + (wave_speed * wave_speed * stiffness)
    system_inv = np.linalg.inv(system)

    previous = np.zeros(len(dof_x), dtype=np.float64)
    current = np.zeros(len(dof_x), dtype=np.float64)
    output = np.zeros(len(source), dtype=np.float64)

    alpha = (2.0 * mass / (dt * dt)) + (damping * mass / dt)
    beta = -(mass / (dt * dt))
    total_steps = max(1, len(source))
    started_at = time.monotonic()
    next_progress_at = started_at + WORKER_PROGRESS_INTERVAL_S
    for index, source_sample in enumerate(source):
        rhs = alpha @ current + beta @ previous + source_sample * source_vector
        upcoming = system_inv @ rhs
        output[index] = float(readout_shape @ upcoming)
        previous = current
        current = upcoming
        now = time.monotonic()
        if now >= next_progress_at:
            completed = index + 1
            _emit_progress(
                percent=(100.0 * completed / total_steps),
                absolute=f"{completed}/{total_steps} steps",
                detail="solving",
            )
            while now >= next_progress_at:
                next_progress_at += WORKER_PROGRESS_INTERVAL_S

    raw_peak = float(np.max(np.abs(output))) if len(output) else 0.0
    radiated = radiated_audio_from_pressure(output, sample_rate)
    organ_peak = 0.0
    if acoustic_profile.amplifier_organ is not None:
        organ = apply_resonator(radiated, sample_rate, acoustic_profile.amplifier_organ)
        organ_peak = float(np.max(np.abs(organ))) if len(organ) else 0.0
        organ_gain = 10.0 ** (acoustic_profile.amplifier_organ.gain_db / 20.0)
        radiated = radiated + (acoustic_profile.amplifier_organ.mix * organ_gain * organ)
        final_peak = float(np.max(np.abs(radiated))) if len(radiated) else 0.0
        if final_peak > 1e-9:
            radiated = NORMALIZED_AUDIO_PEAK * radiated / final_peak
    radiated_peak = float(np.max(np.abs(radiated))) if len(radiated) else 0.0

    return radiated, {
        "damping": damping,
        "tract_length_m": tract_length_m,
        "num_cells": float(num_cells),
        "wave_speed_m_per_s": wave_speed,
        "source_position_m": source_center,
        "readout_position_m": readout_center,
        "output_peak_before_radiation": raw_peak,
        "radiated_peak": radiated_peak,
        "amplifier_organ_peak": organ_peak,
        "amplifier_organ_present": 1.0 if acoustic_profile.amplifier_organ is not None else 0.0,
        **source_metrics,
    }


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.debug("Worker writing WAV path=%s samples=%d sample_rate=%d", path, len(samples), sample_rate)
    pcm = bytearray()
    for sample in samples:
        encoded = int(round(max(-1.0, min(1.0, float(sample))) * 32767.0))
        pcm.extend(encoded.to_bytes(2, byteorder="little", signed=True))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(bytes(pcm))


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        logger.critical("Invalid FEniCSx worker invocation argv=%s", argv)
        raise SystemExit("usage: _fenicsx_worker.py <input.json> <output.wav> <diagnostics.json>")

    input_path = Path(argv[1])
    output_wav_path = Path(argv[2])
    diagnostics_path = Path(argv[3])

    payload = json.loads(input_path.read_text(encoding="utf-8"))
    logger.debug("Worker loaded payload from %s", input_path)
    _emit_progress(percent=0.0, absolute="0/0 steps", detail="initializing")
    samples, metrics = _simulate_pressure(payload)
    _emit_progress(percent=100.0, absolute=f"{len(samples)}/{len(samples)} steps", detail="completed")
    _write_wav(output_wav_path, samples, int(payload["sample_rate"]))
    diagnostics_path.write_text(
        json.dumps(
            {
                "sample_rate": int(payload["sample_rate"]),
                "sample_count": int(len(samples)),
                "duration_s": float(len(samples) / int(payload["sample_rate"])),
                "metrics": metrics,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    logger.info("Worker finished chunk=%s output=%s diagnostics=%s", payload.get("chunk_id"), output_wav_path, diagnostics_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
