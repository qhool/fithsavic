from __future__ import annotations

from typing import Any

import numpy as np

from src.speech.backends.acoustic_signal import ClackSynthesisSettings, synthesize_clack_burst
from src.speech.backends.fenicsx.components.base import ComponentResult, FenicsxComponent
from src.speech.backends.fenicsx.model import ComponentSpec, InputSpec, OutputSpec, ParameterSpec


def _float_param(parameters: dict[str, Any], name: str, fallback_name: str | None = None, default: float = 0.0) -> float:
    value = parameters.get(name)
    if value is None and fallback_name is not None:
        value = parameters.get(fallback_name)
    if value is None:
        value = default
    return float(value)


class ClackSourceComponent(FenicsxComponent):
    spec = ComponentSpec(
        key="clack_source",
        inputs=(InputSpec("clacks", "event_stream"),),
        parameters=(
            ParameterSpec("clack_gain_db", "scalar", required=False),
            ParameterSpec("default_clack_gain_db", "scalar"),
            ParameterSpec("hardness_scale", "scalar", required=False),
            ParameterSpec("default_hardness_scale", "scalar"),
            ParameterSpec("soft_width_ms", "scalar", required=False),
            ParameterSpec("default_soft_width_ms", "scalar"),
            ParameterSpec("hard_width_ms", "scalar", required=False),
            ParameterSpec("default_hard_width_ms", "scalar"),
            ParameterSpec("soft_damping_scale", "scalar", required=False),
            ParameterSpec("default_soft_damping_scale", "scalar"),
            ParameterSpec("hard_damping_scale", "scalar", required=False),
            ParameterSpec("default_hard_damping_scale", "scalar"),
        ),
        outputs=(OutputSpec("clack", "signal"),),
    )

    def run(self, *, inputs, parameters, runtime) -> ComponentResult:
        clacks = inputs["clacks"]
        if not isinstance(clacks, list):
            raise ValueError("clacks input must be a list")
        length = len(next(iter(runtime.payload["channels"].values())))
        signal = np.zeros(length, dtype=np.float64)
        gain_db = _float_param(parameters, "clack_gain_db", "default_clack_gain_db", default=0.0)
        gain = 10.0 ** (gain_db / 20.0)
        settings = ClackSynthesisSettings(
            gain=gain,
            hardness_scale=_float_param(parameters, "hardness_scale", "default_hardness_scale", default=1.0),
            soft_width_ms=_float_param(parameters, "soft_width_ms", "default_soft_width_ms", default=12.0),
            hard_width_ms=_float_param(parameters, "hard_width_ms", "default_hard_width_ms", default=8.0),
            soft_damping_scale=_float_param(
                parameters,
                "soft_damping_scale",
                "default_soft_damping_scale",
                default=1.0,
            ),
            hard_damping_scale=_float_param(
                parameters,
                "hard_damping_scale",
                "default_hard_damping_scale",
                default=0.85,
            ),
        )
        for index, clack in enumerate(clacks):
            closure = float(clack["closure_drive"])
            start_index = max(0, min(length - 1, int(round(float(clack["local_t"]) * runtime.sample_rate))))
            burst = synthesize_clack_burst(
                sample_rate=runtime.sample_rate,
                closure_drive=closure,
                seed=runtime.seed + index,
                settings=settings,
            )
            end_index = min(length, start_index + len(burst))
            signal[start_index:end_index] += burst[: end_index - start_index]
        return ComponentResult(
            outputs={"clack": signal},
            metrics={
                "peak": float(np.max(np.abs(signal))) if len(signal) else 0.0,
                "count": float(len(clacks)),
            },
        )
