from __future__ import annotations

import json
from pathlib import Path
import sys
import wave

import numpy as np

from src.logging_utils import get_logger
from src.speech.backends.fenicsx.components import ComponentRuntimeContext, register_component, register_default_components
from src.speech.backends.fenicsx.model import (
    FenicsxModelWiring,
    FenicsxSimulationConfig,
    default_fenicsx_model_wiring,
    legacy_simulation_overrides,
    load_default_simulation_config,
)
from src.speech.backends.fenicsx.wirings import (
    compile_wiring_plan,
    register_wiring,
    resolve_input_binding,
    resolve_parameter_binding,
    resolve_wiring,
)


logger = get_logger(__name__)
PROGRESS_PREFIX = "PROGRESS"
register_default_components()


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
    pcm = bytearray()
    for sample in samples:
        encoded = int(round(max(-1.0, min(1.0, float(sample))) * 32767.0))
        pcm.extend(encoded.to_bytes(2, byteorder="little", signed=True))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(bytes(pcm))


def register_worker_component(key: str, factory) -> None:
    register_component(key, factory)


def register_model_wiring(wiring) -> None:
    register_wiring(wiring)


def _normalize_simulation_config(payload: dict[str, object]) -> FenicsxSimulationConfig:
    simulation_payload = payload.get("simulation")
    if isinstance(simulation_payload, dict):
        return FenicsxSimulationConfig.from_payload(simulation_payload)
    simulation = load_default_simulation_config()
    legacy_model_payload = payload.get("model")
    legacy_settings_payload = payload.get("settings")
    model = None
    if isinstance(legacy_model_payload, dict):
        model_key = legacy_model_payload.get("model_key")
        if isinstance(model_key, str):
            model = FenicsxModelWiring(model_key=model_key)
    acoustic_updates = None
    if isinstance(legacy_settings_payload, dict):
        acoustic_updates = {"tract": dict(legacy_settings_payload)}
    active_wiring, config_updates = legacy_simulation_overrides(model=model)
    if acoustic_updates:
        config_updates.update(acoustic_updates)
    if active_wiring or config_updates:
        return simulation.with_overrides(active_wiring=active_wiring, config_updates=config_updates)
    return simulation


def _available_payload_sources(payload: dict[str, object]) -> dict[str, str]:
    channels = payload.get("channels", {})
    if not isinstance(channels, dict):
        raise ValueError("payload.channels must be a mapping")
    sources = {name: "signal" for name in channels.keys()}
    sources["clacks"] = "event_stream"
    sources["breaths"] = "event_stream"
    return sources


def _resolve_final_audio(component_outputs: dict[str, dict[str, object]]) -> np.ndarray:
    if "audio" in component_outputs and "audio" in component_outputs["audio"]:
        return np.asarray(component_outputs["audio"]["audio"], dtype=np.float64)
    if not component_outputs:
        raise ValueError("wiring produced no component outputs")
    last_component_name = next(reversed(component_outputs))
    outputs = component_outputs[last_component_name]
    if len(outputs) != 1:
        raise ValueError("unable to infer final audio output")
    return np.asarray(next(iter(outputs.values())), dtype=np.float64)


def simulate_payload(
    payload: dict[str, object],
    *,
    simulation_config: FenicsxSimulationConfig | None = None,
    progress_callback=None,
) -> tuple[np.ndarray, dict[str, object]]:
    logger.info(
        "Worker simulating chunk=%s speaker=%s sample_rate=%s",
        payload.get("chunk_id"),
        payload.get("speaker_id"),
        payload.get("sample_rate"),
    )
    resolved_simulation = simulation_config or _normalize_simulation_config(payload)
    wiring = resolve_wiring(resolved_simulation.active_wiring)
    speaker_payload = payload.get("speaker") if isinstance(payload.get("speaker"), dict) else None
    compiled_plan = compile_wiring_plan(
        wiring=wiring,
        simulation_config=resolved_simulation,
        available_sources=_available_payload_sources(payload),
        speaker_payload=speaker_payload,
    )
    payload_sources: dict[str, object] = {
        **{name: np.array(series, dtype=np.float64) for name, series in payload["channels"].items()},
        "clacks": payload.get("clacks", []),
        "breaths": payload.get("breaths", []),
    }
    runtime = ComponentRuntimeContext(
        sample_rate=int(payload["sample_rate"]),
        seed=int(payload["seed"]),
        payload=payload,
        progress_callback=progress_callback,
    )
    component_outputs: dict[str, dict[str, object]] = {}
    component_metrics: dict[str, dict[str, float]] = {}
    for compiled_component in compiled_plan.components:
        definition = compiled_component.definition
        resolved_inputs = {
            name: resolve_input_binding(
                binding,
                payload_sources=payload_sources,
                component_outputs=component_outputs,
            )
            for name, binding in definition.input_bindings.items()
        }
        resolved_parameters = {
            name: resolve_parameter_binding(
                binding,
                simulation_config=resolved_simulation,
                speaker_payload=speaker_payload,
            )
            for name, binding in definition.parameter_bindings.items()
        }
        result = compiled_component.component.run(
            inputs=resolved_inputs,
            parameters=resolved_parameters,
            runtime=runtime,
        )
        component_outputs[definition.name] = dict(result.outputs)
        component_metrics[definition.name] = {
            metric_name: float(metric_value)
            for metric_name, metric_value in result.metrics.items()
        }
    audio = _resolve_final_audio(component_outputs)
    return audio, {
        "model": {
            "active_wiring": resolved_simulation.active_wiring,
            "component_count": float(len(compiled_plan.components)),
        },
        **component_metrics,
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
