from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

from src.speech.backends.fenicsx.components import FenicsxComponent, resolve_component_factory
from src.speech.backends.fenicsx.model import (
    BindingRef,
    ComponentInstanceDefinition,
    FenicsxSimulationConfig,
    OutputSpec,
    WiringDefinition,
    get_nested_value,
    has_nested_value,
)


@dataclass(frozen=True)
class CompiledComponentInstance:
    definition: ComponentInstanceDefinition
    component: FenicsxComponent
    dependencies: tuple[str, ...]


@dataclass(frozen=True)
class CompiledWiringPlan:
    wiring: WiringDefinition
    components: tuple[CompiledComponentInstance, ...]


def _validate_binding_name(
    *,
    declared: set[str],
    provided: dict[str, BindingRef],
    component_name: str,
    binding_kind: str,
) -> None:
    unknown = sorted(set(provided.keys()) - declared)
    if unknown:
        raise ValueError(f"{component_name} has unknown {binding_kind} bindings: {', '.join(unknown)}")


def _resolve_component_output(
    *,
    component_defs: dict[str, ComponentInstanceDefinition],
    component_specs: dict[str, FenicsxComponent],
    binding: BindingRef,
) -> OutputSpec:
    dependency_name, output_name = binding.component_target()
    if dependency_name not in component_defs:
        raise ValueError(f"binding references unknown component {dependency_name!r}")
    try:
        return component_specs[dependency_name].spec.output_spec(output_name)
    except KeyError as exc:
        raise ValueError(
            f"binding references unknown output {binding.path!r}"
        ) from exc


def compile_wiring_plan(
    *,
    wiring: WiringDefinition,
    simulation_config: FenicsxSimulationConfig,
    available_sources: dict[str, str],
    speaker_payload: dict[str, object] | None,
) -> CompiledWiringPlan:
    component_defs: dict[str, ComponentInstanceDefinition] = {}
    component_instances: dict[str, FenicsxComponent] = {}
    for definition in wiring.components:
        if definition.name in component_defs:
            raise ValueError(f"duplicate component instance name {definition.name!r}")
        component_defs[definition.name] = definition
        component_instances[definition.name] = resolve_component_factory(definition.component_key)()

    dependencies: dict[str, set[str]] = {name: set() for name in component_defs}
    reverse_edges: dict[str, set[str]] = {name: set() for name in component_defs}
    indegree: dict[str, int] = {name: 0 for name in component_defs}

    for name, definition in component_defs.items():
        component = component_instances[name]
        spec = component.spec
        input_specs = {item.name: item for item in spec.inputs}
        param_specs = {item.name: item for item in spec.parameters}
        _validate_binding_name(
            declared=set(input_specs.keys()),
            provided=definition.input_bindings,
            component_name=name,
            binding_kind="input",
        )
        _validate_binding_name(
            declared=set(param_specs.keys()),
            provided=definition.parameter_bindings,
            component_name=name,
            binding_kind="parameter",
        )
        for input_name, input_spec in input_specs.items():
            binding = definition.input_bindings.get(input_name)
            if binding is None:
                if input_spec.required:
                    raise ValueError(f"{name}.{input_name} is missing an input binding")
                continue
            if binding.source_kind in {"signal", "event_stream"}:
                if binding.path not in available_sources:
                    raise ValueError(f"{name}.{input_name} references unknown source {binding.path!r}")
                if available_sources[binding.path] != input_spec.kind:
                    raise ValueError(
                        f"{name}.{input_name} expects {input_spec.kind}, got {available_sources[binding.path]} from {binding.path!r}"
                    )
                continue
            if binding.source_kind == "component_output":
                output_spec = _resolve_component_output(
                    component_defs=component_defs,
                    component_specs=component_instances,
                    binding=binding,
                )
                if output_spec.kind != input_spec.kind:
                    raise ValueError(
                        f"{name}.{input_name} expects {input_spec.kind}, got {output_spec.kind} from {binding.path!r}"
                    )
                dependency_name, _ = binding.component_target()
                if dependency_name != name and dependency_name not in dependencies[name]:
                    dependencies[name].add(dependency_name)
                    reverse_edges[dependency_name].add(name)
                    indegree[name] += 1
                continue
            raise ValueError(f"{name}.{input_name} has unsupported input source kind {binding.source_kind!r}")

        for param_name, param_spec in param_specs.items():
            binding = definition.parameter_bindings.get(param_name)
            if binding is None:
                if param_spec.required:
                    raise ValueError(f"{name}.{param_name} is missing a parameter binding")
                continue
            if binding.source_kind == "config_value":
                if not simulation_config.has_config_value(binding.path):
                    raise ValueError(f"{name}.{param_name} references missing config value {binding.path!r}")
                continue
            if binding.source_kind == "speaker_field":
                if speaker_payload is None:
                    if param_spec.required:
                        raise ValueError(f"{name}.{param_name} requires speaker field {binding.path!r} but no speaker payload is available")
                    continue
                if not has_nested_value(speaker_payload, binding.path) and param_spec.required:
                    raise ValueError(f"{name}.{param_name} references missing speaker field {binding.path!r}")
                continue
            raise ValueError(f"{name}.{param_name} has unsupported parameter source kind {binding.source_kind!r}")

    ready = deque(sorted(name for name, degree in indegree.items() if degree == 0))
    ordered: list[str] = []
    while ready:
        name = ready.popleft()
        ordered.append(name)
        for dependent in sorted(reverse_edges[name]):
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                ready.append(dependent)
    if len(ordered) != len(component_defs):
        raise ValueError("wiring contains a dependency cycle")

    compiled = tuple(
        CompiledComponentInstance(
            definition=component_defs[name],
            component=component_instances[name],
            dependencies=tuple(sorted(dependencies[name])),
        )
        for name in ordered
    )
    return CompiledWiringPlan(wiring=wiring, components=compiled)


def resolve_input_binding(
    binding: BindingRef,
    *,
    payload_sources: dict[str, Any],
    component_outputs: dict[str, dict[str, Any]],
) -> Any:
    if binding.source_kind in {"signal", "event_stream"}:
        return payload_sources[binding.path]
    if binding.source_kind == "component_output":
        component_name, output_name = binding.component_target()
        return component_outputs[component_name][output_name]
    raise ValueError(f"unsupported input binding source kind {binding.source_kind!r}")


def resolve_parameter_binding(
    binding: BindingRef,
    *,
    simulation_config: FenicsxSimulationConfig,
    speaker_payload: dict[str, object] | None,
) -> Any:
    if binding.source_kind == "config_value":
        return simulation_config.get_config_value(binding.path)
    if binding.source_kind == "speaker_field":
        if speaker_payload is None:
            return None
        return get_nested_value(speaker_payload, binding.path) if has_nested_value(speaker_payload, binding.path) else None
    raise ValueError(f"unsupported parameter binding source kind {binding.source_kind!r}")
