from __future__ import annotations

import numpy as np

from src.speech.backends.fenicsx.components.base import ComponentResult, FenicsxComponent
from src.speech.backends.fenicsx.model import ComponentSpec, InputSpec, OutputSpec, ParameterSpec


def _colored_noise(length: int, amplitudes: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    white = rng.uniform(-1.0, 1.0, length).astype(np.float64)
    filtered = np.zeros(length, dtype=np.float64)
    state = 0.0
    for index, value in enumerate(white):
        state = 0.82 * state + 0.18 * float(value)
        filtered[index] = float(value) - state
    return filtered * amplitudes


class NoiseSourceComponent(FenicsxComponent):
    spec = ComponentSpec(
        key="noise_source",
        inputs=(
            InputSpec("pressure_norm", "signal"),
            InputSpec("noise_gate", "signal"),
        ),
        parameters=(ParameterSpec("amplitude_scale", "scalar"),),
        outputs=(OutputSpec("noise", "signal"),),
    )

    def run(self, *, inputs, parameters, runtime) -> ComponentResult:
        pressure_norm = np.asarray(inputs["pressure_norm"], dtype=np.float64)
        noise_gate = np.asarray(inputs["noise_gate"], dtype=np.float64)
        amplitude_scale = float(parameters["amplitude_scale"])
        noise_amplitude = amplitude_scale * pressure_norm * noise_gate
        signal = _colored_noise(len(pressure_norm), noise_amplitude, seed=runtime.seed)
        return ComponentResult(
            outputs={"noise": signal},
            metrics={"peak": float(np.max(np.abs(signal))) if len(signal) else 0.0},
        )
