from __future__ import annotations

import math
from dataclasses import dataclass

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - exercised in reduced test envs
    np = None


NORMALIZED_AUDIO_PEAK = 0.68


def midi_to_hz(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((float(midi_note) - 69.0) / 12.0))


def base_syrinx_frequencies(base_register_midi: int | None) -> tuple[float, float]:
    if base_register_midi is None:
        base_hz = 440.0
    else:
        base_hz = midi_to_hz(base_register_midi)
    return base_hz * 0.985, base_hz * 1.015


@dataclass(frozen=True)
class ClackSynthesisSettings:
    gain: float = 1.0
    hardness_scale: float = 1.0
    soft_width_ms: float = 12.0
    hard_width_ms: float = 8.0
    soft_damping_scale: float = 1.0
    hard_damping_scale: float = 0.85


@dataclass(frozen=True)
class AmplifierOrganSettings:
    resonance_hz: float
    bandwidth_hz: float = 140.0
    gain_db: float = 0.0
    mix: float = 1.0


def synthesize_clack_burst(
    *,
    sample_rate: int,
    closure_drive: float,
    seed: int,
    settings: ClackSynthesisSettings | None = None,
) -> np.ndarray:
    if np is None:
        raise ModuleNotFoundError("numpy is required for synthesize_clack_burst")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    config = settings or ClackSynthesisSettings()
    morph = max(0.0, min(1.0, (float(closure_drive) - 0.35) / 0.65))
    width_ms = ((1.0 - morph) * config.soft_width_ms) + (morph * config.hard_width_ms)
    damping_scale = ((1.0 - morph) * config.soft_damping_scale) + (morph * config.hard_damping_scale)
    burst_decay_s = max(0.004, (width_ms / 1000.0) * max(0.35, damping_scale))
    body_decay_s = max(0.006, burst_decay_s * 1.8)
    tail_length = max(8, int(round(6.0 * body_decay_s * sample_rate)))

    rng = np.random.default_rng(seed)
    white = rng.uniform(-1.0, 1.0, tail_length).astype(np.float64)

    highpassed = np.empty_like(white)
    highpassed[0] = white[0]
    if tail_length > 1:
        highpassed[1:] = white[1:] - 0.92 * white[:-1]

    bandpassed = np.zeros_like(white)
    state = 0.0
    for index, value in enumerate(white):
        state = 0.72 * state + 0.28 * float(value)
        bandpassed[index] = float(value) - state

    t = np.arange(tail_length, dtype=np.float64) / float(sample_rate)
    fast_env = np.exp(-t / burst_decay_s)
    body_env = np.exp(-t / body_decay_s)
    body_frequency_hz = 180.0 + (140.0 * morph)
    body = np.sin(2.0 * math.pi * body_frequency_hz * t) * body_env

    burst = (0.9 * highpassed * fast_env) + (0.3 * bandpassed * body_env) + (0.06 * body)
    burst = dc_block_filter(burst, pole=0.97)

    peak = float(np.max(np.abs(burst))) if len(burst) else 0.0
    amplitude = float(closure_drive) * config.gain * config.hardness_scale
    if peak > 1e-9:
        burst = (amplitude / peak) * burst
    return burst


def dc_block_filter(samples: np.ndarray, *, pole: float = 0.995) -> np.ndarray:
    if np is None:
        raise ModuleNotFoundError("numpy is required for dc_block_filter")
    if samples.ndim != 1:
        raise ValueError("dc_block_filter expects a 1-D array")
    if len(samples) == 0:
        return samples.copy()
    output = np.zeros_like(samples, dtype=np.float64)
    previous_x = float(samples[0])
    previous_y = 0.0
    for index, value in enumerate(samples):
        current_x = float(value)
        current_y = current_x - previous_x + pole * previous_y
        output[index] = current_y
        previous_x = current_x
        previous_y = current_y
    return output


def radiated_audio_from_pressure(pressure: np.ndarray, sample_rate: int) -> np.ndarray:
    if np is None:
        raise ModuleNotFoundError("numpy is required for radiated_audio_from_pressure")
    if pressure.ndim != 1:
        raise ValueError("radiated_audio_from_pressure expects a 1-D array")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if len(pressure) == 0:
        return pressure.copy()

    centered = pressure.astype(np.float64, copy=True)
    centered -= float(np.mean(centered))

    differentiated = np.zeros_like(centered, dtype=np.float64)
    if len(centered) > 1:
        differentiated[1:] = np.diff(centered) * float(sample_rate)

    output = dc_block_filter(differentiated)
    peak = float(np.max(np.abs(output))) if len(output) else 0.0
    if peak > 1e-9:
        output = NORMALIZED_AUDIO_PEAK * output / peak
    return output


def apply_resonator(
    samples: np.ndarray,
    sample_rate: int,
    settings: AmplifierOrganSettings,
) -> np.ndarray:
    if np is None:
        raise ModuleNotFoundError("numpy is required for apply_resonator")
    if samples.ndim != 1:
        raise ValueError("apply_resonator expects a 1-D array")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if len(samples) == 0:
        return samples.copy()

    resonance_hz = max(1e-6, float(settings.resonance_hz))
    bandwidth_hz = max(1e-6, float(settings.bandwidth_hz))
    q = max(1e-6, resonance_hz / bandwidth_hz)
    omega = 2.0 * math.pi * resonance_hz / float(sample_rate)
    alpha = math.sin(omega) / (2.0 * q)

    b0 = alpha
    b1 = 0.0
    b2 = -alpha
    a0 = 1.0 + alpha
    a1 = -2.0 * math.cos(omega)
    a2 = 1.0 - alpha

    b0 /= a0
    b1 /= a0
    b2 /= a0
    a1 /= a0
    a2 /= a0

    output = np.zeros_like(samples, dtype=np.float64)
    x1 = 0.0
    x2 = 0.0
    y1 = 0.0
    y2 = 0.0
    for index, sample in enumerate(samples):
        x0 = float(sample)
        y0 = (b0 * x0) + (b1 * x1) + (b2 * x2) - (a1 * y1) - (a2 * y2)
        output[index] = y0
        x2 = x1
        x1 = x0
        y2 = y1
        y1 = y0
    return output
