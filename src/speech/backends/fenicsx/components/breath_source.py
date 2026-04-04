from __future__ import annotations

from typing import Any
import math

import numpy as np

from src.speech.backends.fenicsx.components.base import ComponentResult, FenicsxComponent
from src.speech.backends.fenicsx.model import ComponentSpec, InputSpec, OutputSpec, ParameterSpec


def _float_param(parameters: dict[str, Any], name: str, fallback_name: str | None = None, default: float = 0.0) -> float:
    value = parameters.get(name)
    if value is None and fallback_name is not None:
        value = parameters.get(fallback_name)
    if value is None:
        value = default
    return float(value)


def _lowpass(signal: np.ndarray, alpha: float) -> np.ndarray:
    output = np.zeros(len(signal), dtype=np.float64)
    state = 0.0
    for index, value in enumerate(signal):
        state = ((1.0 - alpha) * state) + (alpha * float(value))
        output[index] = state
    return output


def _highpass(signal: np.ndarray, alpha: float) -> np.ndarray:
    return signal - _lowpass(signal, alpha)


class BreathSourceComponent(FenicsxComponent):
    spec = ComponentSpec(
        key="breath_source",
        inputs=(InputSpec("breaths", "event_stream"),),
        parameters=(
            ParameterSpec("default_nasal_fraction", "scalar"),
            ParameterSpec("mouth_highpass_alpha", "scalar"),
            ParameterSpec("nose_lowpass_alpha", "scalar"),
            ParameterSpec("nasal_noise_scale", "scalar"),
        ),
        outputs=(OutputSpec("breath", "signal"),),
    )

    def run(self, *, inputs, parameters, runtime) -> ComponentResult:
        breaths = inputs["breaths"]
        if not isinstance(breaths, list):
            raise ValueError("breaths input must be a list")
        length = len(next(iter(runtime.payload["channels"].values())))
        signal = np.zeros(length, dtype=np.float64)
        if not breaths:
            return ComponentResult(outputs={"breath": signal}, metrics={"peak": 0.0, "count": 0.0})

        rng = np.random.default_rng(runtime.seed)
        for breath in breaths:
            start_index = max(0, min(length - 1, int(round(float(breath["start"]) * runtime.sample_rate))))
            breath_length = max(1, int(round(float(breath["duration"]) * runtime.sample_rate)))
            end_index = min(length, start_index + breath_length)
            if end_index <= start_index:
                continue
            local_length = end_index - start_index
            drive = float(breath.get("drive", 0.0))
            nasal_fraction = float(
                breath.get("nasal_fraction", _float_param(parameters, "default_nasal_fraction", default=0.35))
            )
            envelope = np.sin(np.linspace(0.0, math.pi, local_length, endpoint=True)) ** 2
            white = rng.uniform(-1.0, 1.0, local_length).astype(np.float64)
            mouth_noise = _highpass(white, _float_param(parameters, "mouth_highpass_alpha"))
            nose_noise = _lowpass(white, _float_param(parameters, "nose_lowpass_alpha"))
            mixed = ((1.0 - nasal_fraction) * mouth_noise) + (
                _float_param(parameters, "nasal_noise_scale") * nasal_fraction * nose_noise
            )
            signal[start_index:end_index] += drive * envelope * mixed
        return ComponentResult(
            outputs={"breath": signal},
            metrics={
                "peak": float(np.max(np.abs(signal))) if len(signal) else 0.0,
                "count": float(len(breaths)),
            },
        )
