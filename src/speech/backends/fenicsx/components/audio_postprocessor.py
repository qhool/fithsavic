from __future__ import annotations

from typing import Any

import numpy as np

from src.speech.backends.acoustic_signal import AmplifierOrganSettings, apply_resonator, radiated_audio_from_pressure
from src.speech.backends.fenicsx.components.base import ComponentResult, FenicsxComponent
from src.speech.backends.fenicsx.model import ComponentSpec, InputSpec, OutputSpec, ParameterSpec


def _float_param(parameters: dict[str, Any], name: str, fallback_name: str | None = None, default: float = 0.0) -> float:
    value = parameters.get(name)
    if value is None and fallback_name is not None:
        value = parameters.get(fallback_name)
    if value is None:
        value = default
    return float(value)


class AudioPostprocessorComponent(FenicsxComponent):
    spec = ComponentSpec(
        key="audio_postprocessor",
        inputs=(InputSpec("pressure", "signal"),),
        parameters=(
            ParameterSpec("amplifier_organ", "object", required=False),
            ParameterSpec("normalize_target_peak", "scalar"),
            ParameterSpec("default_amplifier_bandwidth_hz", "scalar"),
            ParameterSpec("default_amplifier_gain_db", "scalar"),
            ParameterSpec("default_amplifier_mix", "scalar"),
        ),
        outputs=(OutputSpec("audio", "signal"),),
    )

    def run(self, *, inputs, parameters, runtime) -> ComponentResult:
        pressure = np.asarray(inputs["pressure"], dtype=np.float64)
        radiated = radiated_audio_from_pressure(pressure, runtime.sample_rate)
        organ_peak = 0.0
        organ_data = parameters.get("amplifier_organ")
        organ_settings = None
        if isinstance(organ_data, dict):
            organ_settings = AmplifierOrganSettings(
                resonance_hz=float(organ_data["resonance_hz"]),
                bandwidth_hz=float(
                    organ_data.get(
                        "bandwidth_hz",
                        _float_param(parameters, "default_amplifier_bandwidth_hz"),
                    )
                ),
                gain_db=float(
                    organ_data.get(
                        "gain_db",
                        _float_param(parameters, "default_amplifier_gain_db"),
                    )
                ),
                mix=float(
                    organ_data.get(
                        "mix",
                        _float_param(parameters, "default_amplifier_mix"),
                    )
                ),
            )
        if organ_settings is not None:
            organ = apply_resonator(radiated, runtime.sample_rate, organ_settings)
            organ_peak = float(np.max(np.abs(organ))) if len(organ) else 0.0
            organ_gain = 10.0 ** (organ_settings.gain_db / 20.0)
            radiated = radiated + (organ_settings.mix * organ_gain * organ)
            final_peak = float(np.max(np.abs(radiated))) if len(radiated) else 0.0
            if final_peak > 1e-9:
                radiated = _float_param(parameters, "normalize_target_peak") * radiated / final_peak
        return ComponentResult(
            outputs={"audio": radiated},
            metrics={
                "radiated_peak": float(np.max(np.abs(radiated))) if len(radiated) else 0.0,
                "amplifier_organ_peak": organ_peak,
                "amplifier_organ_present": 1.0 if organ_settings is not None else 0.0,
            },
        )
