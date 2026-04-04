from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import tomllib
import wave

from src.logging_utils import get_logger


logger = get_logger(__name__)
DEFAULT_FENICSX_MODEL_KEY = "default"
DEFAULT_FENICSX_WIRING_KEY = DEFAULT_FENICSX_MODEL_KEY


def _stable_seed(*parts: str) -> int:
    seed = 2166136261
    for part in parts:
        for byte in part.encode("utf-8"):
            seed ^= byte
            seed = (seed * 16777619) & 0xFFFFFFFF
    return seed


def _audio_sample_times(duration: float, sample_rate: int) -> tuple[float, ...]:
    if sample_rate <= 0:
        logger.error("Requested audio sample times with invalid sample_rate=%s", sample_rate)
        raise ValueError("sample_rate must be positive")
    frame_count = max(1, int(round(duration * sample_rate)))
    logger.debug("Generated %d audio sample times for duration=%s", frame_count, duration)
    return tuple(index / sample_rate for index in range(frame_count))


def _read_wav_samples(wav_path: Path) -> tuple[float, ...]:
    logger.debug("Reading worker WAV output from %s", wav_path)
    with wave.open(str(wav_path), "rb") as handle:
        frame_count = handle.getnframes()
        raw_frames = handle.readframes(frame_count)
        sample_width = handle.getsampwidth()
        if sample_width != 2:
            logger.error("Unexpected WAV sample width=%d path=%s", sample_width, wav_path)
            raise ValueError(f"expected 16-bit PCM output, got sample width {sample_width}")
    return tuple(
        int.from_bytes(raw_frames[index:index + 2], byteorder="little", signed=True) / 32767.0
        for index in range(0, len(raw_frames), 2)
    )


def _series_summary(values: tuple[float, ...] | list[float]) -> str:
    if not values:
        return "empty"
    return (
        f"n={len(values)} "
        f"min={min(values):.6g} "
        f"max={max(values):.6g} "
        f"first={values[0]:.6g} "
        f"last={values[-1]:.6g}"
    )


def _split_path(path: str) -> tuple[str, ...]:
    return tuple(part for part in path.split(".") if part)


def get_nested_value(data: Any, path: str) -> Any:
    current = data
    for part in _split_path(path):
        if isinstance(current, dict):
            if part not in current:
                raise KeyError(path)
            current = current[part]
            continue
        raise KeyError(path)
    return current


def has_nested_value(data: Any, path: str) -> bool:
    try:
        get_nested_value(data, path)
    except KeyError:
        return False
    return True


@dataclass(frozen=True)
class InputSpec:
    name: str
    kind: str
    required: bool = True


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    kind: str
    required: bool = True


@dataclass(frozen=True)
class OutputSpec:
    name: str
    kind: str


@dataclass(frozen=True)
class ComponentSpec:
    key: str
    inputs: tuple[InputSpec, ...] = ()
    parameters: tuple[ParameterSpec, ...] = ()
    outputs: tuple[OutputSpec, ...] = ()

    def input_spec(self, name: str) -> InputSpec:
        for spec in self.inputs:
            if spec.name == name:
                return spec
        raise KeyError(name)

    def parameter_spec(self, name: str) -> ParameterSpec:
        for spec in self.parameters:
            if spec.name == name:
                return spec
        raise KeyError(name)

    def output_spec(self, name: str) -> OutputSpec:
        for spec in self.outputs:
            if spec.name == name:
                return spec
        raise KeyError(name)


@dataclass(frozen=True)
class BindingRef:
    source_kind: str
    path: str

    def component_target(self) -> tuple[str, str]:
        if self.source_kind != "component_output":
            raise ValueError("binding does not target a component output")
        component_name, separator, output_name = self.path.partition(".")
        if not separator or not component_name or not output_name:
            raise ValueError(f"invalid component output binding {self.path!r}")
        return component_name, output_name


@dataclass(frozen=True)
class ComponentInstanceDefinition:
    name: str
    component_key: str
    input_bindings: dict[str, BindingRef] = field(default_factory=dict)
    parameter_bindings: dict[str, BindingRef] = field(default_factory=dict)


@dataclass(frozen=True)
class WiringDefinition:
    key: str
    components: tuple[ComponentInstanceDefinition, ...]


@dataclass(frozen=True)
class FenicsxSimulationConfig:
    active_wiring: str = DEFAULT_FENICSX_WIRING_KEY
    config: dict[str, Any] = field(default_factory=dict)
    source_path: Path | None = None

    def to_payload(self) -> dict[str, Any]:
        return {
            "active_wiring": self.active_wiring,
            "config": self.config,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> FenicsxSimulationConfig:
        active_wiring = payload.get("active_wiring", DEFAULT_FENICSX_WIRING_KEY)
        config = payload.get("config", {})
        if not isinstance(active_wiring, str):
            raise ValueError("simulation.active_wiring must be a string")
        if not isinstance(config, dict):
            raise ValueError("simulation.config must be a mapping")
        return cls(active_wiring=active_wiring, config=config)

    @classmethod
    def from_path(cls, path: str | Path) -> FenicsxSimulationConfig:
        resolved_path = Path(path)
        payload = tomllib.loads(resolved_path.read_text(encoding="utf-8"))
        active_wiring = payload.get("active_wiring", DEFAULT_FENICSX_WIRING_KEY)
        config = payload.get("config", {})
        if not isinstance(active_wiring, str):
            raise ValueError(f"{resolved_path} active_wiring must be a string")
        if not isinstance(config, dict):
            raise ValueError(f"{resolved_path} config must be a table")
        return cls(
            active_wiring=active_wiring,
            config=config,
            source_path=resolved_path,
        )

    def with_overrides(self, *, active_wiring: str | None = None, config_updates: dict[str, Any] | None = None) -> FenicsxSimulationConfig:
        merged = dict(self.config)
        if config_updates:
            merged = _deep_merge(merged, config_updates)
        return FenicsxSimulationConfig(
            active_wiring=active_wiring or self.active_wiring,
            config=merged,
            source_path=self.source_path,
        )

    def get_config_value(self, path: str) -> Any:
        return get_nested_value(self.config, path)

    def has_config_value(self, path: str) -> bool:
        return has_nested_value(self.config, path)


def default_simulation_config_path() -> Path:
    return Path(__file__).with_name("default_simulation.toml")


def load_default_simulation_config() -> FenicsxSimulationConfig:
    return FenicsxSimulationConfig.from_path(default_simulation_config_path())


def _deep_merge(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


@dataclass(frozen=True)
class FenicsxAcousticSettings:
    tract_length_m: float = 0.03
    num_cells: int = 48
    wave_speed_m_per_s: float = 340.0
    base_damping: float = 20.0
    aperture_damping_scale: float = 18.0
    constriction_damping_scale: float = 14.0
    source_position_ratio: float = 0.08
    readout_position_ratio: float = 0.94
    source_gain: float = 18.0

    def to_payload(self) -> dict[str, float | int]:
        return {
            "tract_length_m": self.tract_length_m,
            "num_cells": self.num_cells,
            "wave_speed_m_per_s": self.wave_speed_m_per_s,
            "base_damping": self.base_damping,
            "aperture_damping_scale": self.aperture_damping_scale,
            "constriction_damping_scale": self.constriction_damping_scale,
            "source_position_ratio": self.source_position_ratio,
            "readout_position_ratio": self.readout_position_ratio,
            "source_gain": self.source_gain,
        }


@dataclass(frozen=True)
class FenicsxModelWiring:
    model_key: str = DEFAULT_FENICSX_MODEL_KEY
    speaker_profile_adapter: str = "default"
    tone_source: str = "default"
    noise_source: str = "default"
    clack_source: str = "default"
    breath_source: str = "default"
    excitation_mixer: str = "default"
    tract_model: str = "default"
    pressure_solver: str = "default"
    audio_postprocessor: str = "default"

    def to_payload(self) -> dict[str, str]:
        return {
            "model_key": self.model_key,
            "speaker_profile_adapter": self.speaker_profile_adapter,
            "tone_source": self.tone_source,
            "noise_source": self.noise_source,
            "clack_source": self.clack_source,
            "breath_source": self.breath_source,
            "excitation_mixer": self.excitation_mixer,
            "tract_model": self.tract_model,
            "pressure_solver": self.pressure_solver,
            "audio_postprocessor": self.audio_postprocessor,
        }


def default_fenicsx_model_wiring() -> FenicsxModelWiring:
    return FenicsxModelWiring()


def legacy_simulation_overrides(
    *,
    acoustic_settings: FenicsxAcousticSettings | None = None,
    model: FenicsxModelWiring | None = None,
) -> tuple[str | None, dict[str, Any]]:
    config_updates: dict[str, Any] = {}
    active_wiring = model.model_key if model is not None else None
    if acoustic_settings is not None:
        config_updates["tract"] = acoustic_settings.to_payload()
    return active_wiring, config_updates
