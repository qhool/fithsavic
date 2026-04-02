from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Callable
import wave

import numpy as np

try:
    from dolfinx import fem, mesh
except ImportError:
    fem = None
    mesh = None

try:
    from mpi4py import MPI
except ImportError:
    MPI = None

try:
    import ufl
except ImportError:
    ufl = None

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
from src.speech.backends.fenicsx.model import FenicsxModelWiring, default_fenicsx_model_wiring


try:
    from dolfinx.fem import petsc as fem_petsc
except ImportError:
    fem_petsc = None


logger = get_logger(__name__)
TENSION_TO_FREQUENCY_EXPONENT = 2.4
WORKER_PROGRESS_INTERVAL_S = 0.5
PROGRESS_PREFIX = "PROGRESS"


def _assemble_matrix(form):
    if fem is None:
        raise ImportError("dolfinx is required for the default FEniCSx tract model")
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


@dataclass(frozen=True)
class SpeakerProfileState:
    whistle_gain: float
    clack_settings: SpeakerClackRenderSettings
    acoustic_profile: SpeakerAcousticProfile
    base_register_midi: int | None


@dataclass(frozen=True)
class TractModelState:
    mass: np.ndarray
    stiffness: np.ndarray
    dof_x: np.ndarray
    damping: float
    source_vector: np.ndarray
    readout_shape: np.ndarray
    wave_speed: float


class DefaultSpeakerProfileAdapter:
    def adapt(self, payload: dict[str, object]) -> tuple[SpeakerProfileState, dict[str, float]]:
        speaker = payload.get("speaker")
        if not isinstance(speaker, dict):
            return (
                SpeakerProfileState(
                    whistle_gain=1.0,
                    clack_settings=SpeakerClackRenderSettings(synthesis=ClackSynthesisSettings()),
                    acoustic_profile=SpeakerAcousticProfile(),
                    base_register_midi=None,
                ),
                {},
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
        base_register_midi = None
        if speaker.get("base_register_midi") is not None:
            base_register_midi = int(speaker["base_register_midi"])
        return (
            SpeakerProfileState(
                whistle_gain=whistle_gain,
                clack_settings=SpeakerClackRenderSettings(
                    synthesis=ClackSynthesisSettings(
                        gain=clack_gain,
                        hardness_scale=hard_hardness,
                        soft_width_ms=soft_width_ms,
                        hard_width_ms=hard_width_ms,
                        soft_damping_scale=soft_damping_scale,
                        hard_damping_scale=hard_damping_scale,
                    )
                ),
                acoustic_profile=acoustic_profile,
                base_register_midi=base_register_midi,
            ),
            {
                "whistle_gain": float(whistle_gain),
                "tract_length_scale": float(acoustic_profile.tract_length_scale),
                "damping_scale": float(acoustic_profile.damping_scale),
                "source_gain_scale": float(acoustic_profile.source_gain_scale),
            },
        )


class DefaultToneSourceComponent:
    def build(
        self,
        *,
        channels: dict[str, np.ndarray],
        sample_rate: int,
        profile: SpeakerProfileState,
    ) -> tuple[np.ndarray, dict[str, float]]:
        length = len(next(iter(channels.values())))
        dt = 1.0 / sample_rate
        pressure_norm = np.clip(
            0.95 * channels["respiration.air_sac_pressure_drive"]
            + 0.65 * channels["respiration.expiratory_drive"]
            - 0.55 * channels["respiration.inspiratory_brake"],
            0.0,
            1.5,
        )
        left_reference_hz, right_reference_hz = base_syrinx_frequencies(profile.base_register_midi)
        tone = np.zeros(length, dtype=np.float64)
        metrics: dict[str, float] = {
            "pressure_mean": float(np.mean(pressure_norm)),
            "pressure_peak": float(np.max(pressure_norm)),
            "left_reference_hz": float(left_reference_hz),
            "right_reference_hz": float(right_reference_hz),
            "tension_to_frequency_exponent": float(TENSION_TO_FREQUENCY_EXPONENT),
        }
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
            frequency = reference_hz * np.exp(
                TENSION_TO_FREQUENCY_EXPONENT * (channels[tension_name] - 0.5)
            )
            phase = np.cumsum(2.0 * math.pi * frequency * dt)
            amplitude = profile.whistle_gain * 0.35 * pressure_norm * gate
            tone += amplitude * np.sin(phase)
            metrics[f"{side_name}_mean_hz"] = float(np.mean(frequency))
            metrics[f"{side_name}_max_gate"] = float(np.max(gate))
        return tone, metrics


class DefaultNoiseSourceComponent:
    def build(
        self,
        *,
        channels: dict[str, np.ndarray],
        seed: int,
    ) -> tuple[np.ndarray, dict[str, float]]:
        pressure_norm = np.clip(
            0.95 * channels["respiration.air_sac_pressure_drive"]
            + 0.65 * channels["respiration.expiratory_drive"]
            - 0.55 * channels["respiration.inspiratory_brake"],
            0.0,
            1.5,
        )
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
        signal = _colored_noise(len(pressure_norm), noise_amplitude, seed=seed)
        return signal, {"peak": float(np.max(np.abs(signal))) if len(signal) else 0.0}


class DefaultClackSourceComponent:
    def build(
        self,
        *,
        payload: dict[str, object],
        sample_rate: int,
        profile: SpeakerProfileState,
        seed: int,
    ) -> tuple[np.ndarray, dict[str, float]]:
        clacks = payload.get("clacks", [])
        if not isinstance(clacks, list):
            raise ValueError("clacks must be a list")
        length = len(next(iter(payload["channels"].values())))
        signal = np.zeros(length, dtype=np.float64)
        for index, clack in enumerate(clacks):
            closure = float(clack["closure_drive"])
            start_index = max(0, min(length - 1, int(round(float(clack["local_t"]) * sample_rate))))
            burst = synthesize_clack_burst(
                sample_rate=sample_rate,
                closure_drive=closure,
                seed=seed + index,
                settings=profile.clack_settings.synthesis,
            )
            end_index = min(length, start_index + len(burst))
            signal[start_index:end_index] += burst[: end_index - start_index]
        return signal, {
            "peak": float(np.max(np.abs(signal))) if len(signal) else 0.0,
            "count": float(len(clacks)),
        }


class DefaultBreathSourceComponent:
    def build(
        self,
        *,
        payload: dict[str, object],
        sample_rate: int,
        seed: int,
    ) -> tuple[np.ndarray, dict[str, float]]:
        breaths = payload.get("breaths", [])
        if not isinstance(breaths, list):
            raise ValueError("breaths must be a list")
        length = len(next(iter(payload["channels"].values())))
        signal = np.zeros(length, dtype=np.float64)
        if not breaths:
            return signal, {"peak": 0.0, "count": 0.0}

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
        return signal, {
            "peak": float(np.max(np.abs(signal))) if len(signal) else 0.0,
            "count": float(len(breaths)),
        }


class DefaultExcitationMixer:
    def mix(self, parts: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, float]]:
        signal = np.zeros(len(next(iter(parts.values()))), dtype=np.float64)
        metrics: dict[str, float] = {}
        for name, part in parts.items():
            signal += part
            metrics[f"{name}_peak"] = float(np.max(np.abs(part))) if len(part) else 0.0
        metrics["mixed_peak"] = float(np.max(np.abs(signal))) if len(signal) else 0.0
        return signal, metrics


class DefaultTractModelComponent:
    def prepare(
        self,
        *,
        payload: dict[str, object],
        channels: dict[str, np.ndarray],
        profile: SpeakerProfileState,
    ) -> tuple[TractModelState, dict[str, float]]:
        if mesh is None or fem is None or MPI is None or ufl is None:
            raise ImportError("dolfinx, mpi4py, and ufl are required for the default FEniCSx tract model")
        settings = payload["settings"]
        tract_length_m = float(settings["tract_length_m"]) * profile.acoustic_profile.tract_length_scale
        num_cells = int(settings["num_cells"])
        wave_speed = float(settings["wave_speed_m_per_s"]) * profile.acoustic_profile.wave_speed_scale
        source_gain = float(settings["source_gain"]) * profile.acoustic_profile.source_gain_scale
        source_position_ratio = float(settings["source_position_ratio"])
        readout_position_ratio = float(settings["readout_position_ratio"])
        if profile.acoustic_profile.source_position_ratio is not None:
            source_position_ratio = profile.acoustic_profile.source_position_ratio
        if profile.acoustic_profile.readout_position_ratio is not None:
            readout_position_ratio = profile.acoustic_profile.readout_position_ratio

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

        aperture = channels["upper_tract.laryngeal_aperture"]
        tongue_series = np.mean(
            np.stack(
                [
                    channels[name]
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
        jaw_series = channels["jaw.position"]
        mean_aperture = float(np.mean(aperture))
        mean_constriction = float(np.mean(0.45 * tongue_series + 0.55 * (1.0 - jaw_series)))
        damping = profile.acoustic_profile.damping_scale * (
            float(settings["base_damping"])
            + (float(settings["aperture_damping_scale"]) * (1.0 - mean_aperture))
            + (float(settings["constriction_damping_scale"]) * mean_constriction)
        )
        source_center = tract_length_m * source_position_ratio
        readout_center = tract_length_m * readout_position_ratio
        source_width = max(tract_length_m / max(8.0, num_cells / 2.0), tract_length_m * 0.04)
        readout_width = max(tract_length_m / max(8.0, num_cells / 3.0), tract_length_m * 0.03)
        source_shape = np.exp(-((dof_x - source_center) / source_width) ** 2)
        readout_shape = np.exp(-((dof_x - readout_center) / readout_width) ** 2)
        source_vector = source_gain * (mass_dense.getDenseArray().copy() @ source_shape)
        readout_shape /= max(np.sum(readout_shape), 1e-9)
        return (
            TractModelState(
                mass=mass_dense.getDenseArray().copy(),
                stiffness=stiffness_dense.getDenseArray().copy(),
                dof_x=dof_x,
                damping=damping,
                source_vector=source_vector,
                readout_shape=readout_shape,
                wave_speed=wave_speed,
            ),
            {
                "damping": float(damping),
                "tract_length_m": float(tract_length_m),
                "num_cells": float(num_cells),
                "wave_speed_m_per_s": float(wave_speed),
                "source_position_m": float(source_center),
                "readout_position_m": float(readout_center),
                "tract_length_scale": float(profile.acoustic_profile.tract_length_scale),
                "damping_scale": float(profile.acoustic_profile.damping_scale),
                "source_gain_scale": float(profile.acoustic_profile.source_gain_scale),
            },
        )


class DefaultPressureSolverComponent:
    def solve(
        self,
        *,
        source: np.ndarray,
        tract: TractModelState,
        sample_rate: int,
        progress_callback: Callable[[float, str, str], None] | None = None,
    ) -> tuple[np.ndarray, dict[str, float]]:
        dt = 1.0 / sample_rate
        system = (
            tract.mass / (dt * dt)
            + (tract.damping * tract.mass / dt)
            + (tract.wave_speed * tract.wave_speed * tract.stiffness)
        )
        system_inv = np.linalg.inv(system)
        previous = np.zeros(len(tract.dof_x), dtype=np.float64)
        current = np.zeros(len(tract.dof_x), dtype=np.float64)
        output = np.zeros(len(source), dtype=np.float64)
        alpha = (2.0 * tract.mass / (dt * dt)) + (tract.damping * tract.mass / dt)
        beta = -(tract.mass / (dt * dt))
        total_steps = max(1, len(source))
        started_at = time.monotonic()
        next_progress_at = started_at + WORKER_PROGRESS_INTERVAL_S
        for index, source_sample in enumerate(source):
            rhs = alpha @ current + beta @ previous + source_sample * tract.source_vector
            upcoming = system_inv @ rhs
            output[index] = float(tract.readout_shape @ upcoming)
            previous = current
            current = upcoming
            now = time.monotonic()
            if progress_callback is not None and now >= next_progress_at:
                completed = index + 1
                progress_callback(
                    100.0 * completed / total_steps,
                    f"{completed}/{total_steps} steps",
                    "solving",
                )
                while now >= next_progress_at:
                    next_progress_at += WORKER_PROGRESS_INTERVAL_S
        return output, {
            "output_peak_before_radiation": float(np.max(np.abs(output))) if len(output) else 0.0,
        }


class DefaultAudioPostprocessorComponent:
    def render(
        self,
        *,
        pressure: np.ndarray,
        sample_rate: int,
        profile: SpeakerProfileState,
    ) -> tuple[np.ndarray, dict[str, float]]:
        radiated = radiated_audio_from_pressure(pressure, sample_rate)
        organ_peak = 0.0
        if profile.acoustic_profile.amplifier_organ is not None:
            organ = apply_resonator(radiated, sample_rate, profile.acoustic_profile.amplifier_organ)
            organ_peak = float(np.max(np.abs(organ))) if len(organ) else 0.0
            organ_gain = 10.0 ** (profile.acoustic_profile.amplifier_organ.gain_db / 20.0)
            radiated = radiated + (profile.acoustic_profile.amplifier_organ.mix * organ_gain * organ)
            final_peak = float(np.max(np.abs(radiated))) if len(radiated) else 0.0
            if final_peak > 1e-9:
                radiated = NORMALIZED_AUDIO_PEAK * radiated / final_peak
        return radiated, {
            "radiated_peak": float(np.max(np.abs(radiated))) if len(radiated) else 0.0,
            "amplifier_organ_peak": organ_peak,
            "amplifier_organ_present": 1.0 if profile.acoustic_profile.amplifier_organ is not None else 0.0,
        }


@dataclass(frozen=True)
class FenicsxWorkerPipeline:
    speaker_profile_adapter: object
    tone_source: object
    noise_source: object
    clack_source: object
    breath_source: object
    excitation_mixer: object
    tract_model: object
    pressure_solver: object
    audio_postprocessor: object


SPEAKER_PROFILE_ADAPTERS: dict[str, Callable[[], object]] = {"default": DefaultSpeakerProfileAdapter}
TONE_SOURCE_COMPONENTS: dict[str, Callable[[], object]] = {"default": DefaultToneSourceComponent}
NOISE_SOURCE_COMPONENTS: dict[str, Callable[[], object]] = {"default": DefaultNoiseSourceComponent}
CLACK_SOURCE_COMPONENTS: dict[str, Callable[[], object]] = {"default": DefaultClackSourceComponent}
BREATH_SOURCE_COMPONENTS: dict[str, Callable[[], object]] = {"default": DefaultBreathSourceComponent}
EXCITATION_MIXERS: dict[str, Callable[[], object]] = {"default": DefaultExcitationMixer}
TRACT_MODEL_COMPONENTS: dict[str, Callable[[], object]] = {"default": DefaultTractModelComponent}
PRESSURE_SOLVER_COMPONENTS: dict[str, Callable[[], object]] = {"default": DefaultPressureSolverComponent}
AUDIO_POSTPROCESSOR_COMPONENTS: dict[str, Callable[[], object]] = {"default": DefaultAudioPostprocessorComponent}
MODEL_WIRINGS: dict[str, FenicsxModelWiring] = {
    default_fenicsx_model_wiring().model_key: default_fenicsx_model_wiring(),
}


def register_worker_component(registry: dict[str, Callable[[], object]], key: str, factory: Callable[[], object]) -> None:
    registry[key] = factory


def register_model_wiring(wiring: FenicsxModelWiring) -> None:
    MODEL_WIRINGS[wiring.model_key] = wiring


def resolve_model_wiring(payload: dict[str, object]) -> FenicsxModelWiring:
    model_payload = payload.get("model")
    if isinstance(model_payload, dict):
        model_key = model_payload.get("model_key")
        if isinstance(model_key, str) and model_key in MODEL_WIRINGS:
            return MODEL_WIRINGS[model_key]
    return default_fenicsx_model_wiring()


def build_worker_pipeline(wiring: FenicsxModelWiring) -> FenicsxWorkerPipeline:
    return FenicsxWorkerPipeline(
        speaker_profile_adapter=SPEAKER_PROFILE_ADAPTERS[wiring.speaker_profile_adapter](),
        tone_source=TONE_SOURCE_COMPONENTS[wiring.tone_source](),
        noise_source=NOISE_SOURCE_COMPONENTS[wiring.noise_source](),
        clack_source=CLACK_SOURCE_COMPONENTS[wiring.clack_source](),
        breath_source=BREATH_SOURCE_COMPONENTS[wiring.breath_source](),
        excitation_mixer=EXCITATION_MIXERS[wiring.excitation_mixer](),
        tract_model=TRACT_MODEL_COMPONENTS[wiring.tract_model](),
        pressure_solver=PRESSURE_SOLVER_COMPONENTS[wiring.pressure_solver](),
        audio_postprocessor=AUDIO_POSTPROCESSOR_COMPONENTS[wiring.audio_postprocessor](),
    )


def simulate_payload(
    payload: dict[str, object],
    *,
    wiring: FenicsxModelWiring | None = None,
    progress_callback: Callable[[float, str, str], None] | None = None,
) -> tuple[np.ndarray, dict[str, object]]:
    logger.info(
        "Worker simulating chunk=%s speaker=%s sample_rate=%s",
        payload.get("chunk_id"),
        payload.get("speaker_id"),
        payload.get("sample_rate"),
    )
    resolved_wiring = wiring or resolve_model_wiring(payload)
    pipeline = build_worker_pipeline(resolved_wiring)
    sample_rate = int(payload["sample_rate"])
    channels = {
        name: np.array(series, dtype=np.float64)
        for name, series in payload["channels"].items()
    }
    profile, profile_metrics = pipeline.speaker_profile_adapter.adapt(payload)
    tone, tone_metrics = pipeline.tone_source.build(
        channels=channels,
        sample_rate=sample_rate,
        profile=profile,
    )
    noise, noise_metrics = pipeline.noise_source.build(
        channels=channels,
        seed=int(payload["seed"]),
    )
    clacks, clack_metrics = pipeline.clack_source.build(
        payload=payload,
        sample_rate=sample_rate,
        profile=profile,
        seed=int(payload["seed"]) ^ 0x5A17,
    )
    breaths, breath_metrics = pipeline.breath_source.build(
        payload=payload,
        sample_rate=sample_rate,
        seed=int(payload["seed"]) ^ 0x0BEEA7,
    )
    source, mixer_metrics = pipeline.excitation_mixer.mix(
        {
            "tone": tone,
            "noise": noise,
            "clack": clacks,
            "breath": breaths,
        }
    )
    tract, tract_metrics = pipeline.tract_model.prepare(
        payload=payload,
        channels=channels,
        profile=profile,
    )
    pressure, solver_metrics = pipeline.pressure_solver.solve(
        source=source,
        tract=tract,
        sample_rate=sample_rate,
        progress_callback=progress_callback,
    )
    audio, postprocess_metrics = pipeline.audio_postprocessor.render(
        pressure=pressure,
        sample_rate=sample_rate,
        profile=profile,
    )
    return audio, {
        "model": {"model_key": resolved_wiring.model_key},
        "speaker_profile": profile_metrics,
        "tone_source": tone_metrics,
        "noise_source": noise_metrics,
        "clack_source": clack_metrics,
        "breath_source": breath_metrics,
        "excitation_mixer": mixer_metrics,
        "tract_model": tract_metrics,
        "pressure_solver": solver_metrics,
        "audio_postprocessor": postprocess_metrics,
    }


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
    samples, metrics = simulate_payload(
        payload,
        progress_callback=lambda percent, absolute, detail: _emit_progress(
            percent=percent,
            absolute=absolute,
            detail=detail,
        ),
    )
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
    logger.info(
        "Worker finished chunk=%s output=%s diagnostics=%s",
        payload.get("chunk_id"),
        output_wav_path,
        diagnostics_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
