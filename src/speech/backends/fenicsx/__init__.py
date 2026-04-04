from __future__ import annotations

from importlib import import_module
from typing import Any


__all__ = [
    "DEFAULT_FENICSX_MODEL_KEY",
    "BindingRef",
    "ComponentInstanceDefinition",
    "ComponentSpec",
    "FenicsxAcousticSettings",
    "FenicsxModelWiring",
    "FenicsxSimulationConfig",
    "FenicsxPythonBackend",
    "InputSpec",
    "OutputSpec",
    "ParameterSpec",
    "WiringDefinition",
    "_audio_sample_times",
    "_read_wav_samples",
    "_series_summary",
    "_stable_seed",
    "default_fenicsx_model_wiring",
    "default_simulation_config_path",
    "load_default_simulation_config",
]


_MODEL_EXPORTS = {
    "DEFAULT_FENICSX_MODEL_KEY",
    "BindingRef",
    "ComponentInstanceDefinition",
    "ComponentSpec",
    "FenicsxAcousticSettings",
    "FenicsxModelWiring",
    "FenicsxSimulationConfig",
    "InputSpec",
    "OutputSpec",
    "ParameterSpec",
    "WiringDefinition",
    "_audio_sample_times",
    "_read_wav_samples",
    "_series_summary",
    "_stable_seed",
    "default_fenicsx_model_wiring",
    "default_simulation_config_path",
    "load_default_simulation_config",
}


def __getattr__(name: str) -> Any:
    if name == "FenicsxPythonBackend":
        return getattr(import_module("src.speech.backends.fenicsx.backend"), name)
    if name in _MODEL_EXPORTS:
        return getattr(import_module("src.speech.backends.fenicsx.model"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
