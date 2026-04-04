from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.speech.backends.acoustic_signal import base_syrinx_frequencies
from src.speech.backends.fenicsx.components.base import ComponentResult, FenicsxComponent
from src.speech.backends.fenicsx.model import ComponentSpec, InputSpec, OutputSpec, ParameterSpec


def _float_param(parameters: dict[str, Any], name: str, fallback_name: str | None = None, default: float = 0.0) -> float:
    value = parameters.get(name)
    if value is None and fallback_name is not None:
        value = parameters.get(fallback_name)
    if value is None:
        value = default
    return float(value)


class ToneSourceComponent(FenicsxComponent):
    spec = ComponentSpec(
        key="tone_source",
        inputs=(
            InputSpec("pressure_norm", "signal"),
            InputSpec("left_tension", "signal"),
            InputSpec("right_tension", "signal"),
            InputSpec("left_gate", "signal"),
            InputSpec("right_gate", "signal"),
        ),
        parameters=(
            ParameterSpec("base_register_midi", "scalar", required=False),
            ParameterSpec("whistle_vibrato_cents", "scalar", required=False),
            ParameterSpec("tension_to_frequency_exponent", "scalar"),
            ParameterSpec("amplitude_scale", "scalar"),
            ParameterSpec("whistle_gain_base", "scalar"),
            ParameterSpec("whistle_gain_cents_divisor", "scalar"),
            ParameterSpec("whistle_gain_max_bonus", "scalar"),
        ),
        outputs=(OutputSpec("tone", "signal"),),
    )

    def run(self, *, inputs, parameters, runtime) -> ComponentResult:
        pressure_norm = np.asarray(inputs["pressure_norm"], dtype=np.float64)
        left_tension = np.asarray(inputs["left_tension"], dtype=np.float64)
        right_tension = np.asarray(inputs["right_tension"], dtype=np.float64)
        left_gate = np.asarray(inputs["left_gate"], dtype=np.float64)
        right_gate = np.asarray(inputs["right_gate"], dtype=np.float64)
        base_register_midi = parameters.get("base_register_midi")
        left_reference_hz, right_reference_hz = base_syrinx_frequencies(
            None if base_register_midi is None else int(base_register_midi)
        )
        vibrato_cents = _float_param(parameters, "whistle_vibrato_cents", default=0.0)
        whistle_gain = _float_param(parameters, "whistle_gain_base", default=1.0) + min(
            _float_param(parameters, "whistle_gain_max_bonus", default=0.0),
            max(0.0, vibrato_cents) / max(_float_param(parameters, "whistle_gain_cents_divisor", default=1.0), 1e-9),
        )
        exponent = _float_param(parameters, "tension_to_frequency_exponent")
        amplitude_scale = _float_param(parameters, "amplitude_scale")
        dt = 1.0 / runtime.sample_rate
        tone = np.zeros(len(pressure_norm), dtype=np.float64)
        metrics: dict[str, float] = {
            "pressure_mean": float(np.mean(pressure_norm)) if len(pressure_norm) else 0.0,
            "pressure_peak": float(np.max(pressure_norm)) if len(pressure_norm) else 0.0,
            "left_reference_hz": float(left_reference_hz),
            "right_reference_hz": float(right_reference_hz),
            "whistle_gain": float(whistle_gain),
            "tension_to_frequency_exponent": float(exponent),
        }
        for side_name, tension, gate, reference_hz in (
            ("left", left_tension, left_gate, left_reference_hz),
            ("right", right_tension, right_gate, right_reference_hz),
        ):
            frequency = reference_hz * np.exp(exponent * (tension - 0.5))
            phase = np.cumsum(2.0 * math.pi * frequency * dt)
            amplitude = whistle_gain * amplitude_scale * pressure_norm * gate
            tone += amplitude * np.sin(phase)
            metrics[f"{side_name}_mean_hz"] = float(np.mean(frequency)) if len(frequency) else 0.0
            metrics[f"{side_name}_max_gate"] = float(np.max(gate)) if len(gate) else 0.0
        return ComponentResult(outputs={"tone": tone}, metrics=metrics)
