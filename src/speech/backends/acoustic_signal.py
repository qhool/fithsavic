from __future__ import annotations

import math

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - exercised in reduced test envs
    np = None


def midi_to_hz(midi_note: float) -> float:
    return 440.0 * (2.0 ** ((float(midi_note) - 69.0) / 12.0))


def base_syrinx_frequencies(base_register_midi: int | None) -> tuple[float, float]:
    if base_register_midi is None:
        base_hz = 440.0
    else:
        base_hz = midi_to_hz(base_register_midi)
    return base_hz * 0.985, base_hz * 1.015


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
        output = 0.85 * output / peak
    return output
