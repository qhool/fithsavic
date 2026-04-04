from __future__ import annotations

from collections.abc import Callable

from src.speech.backends.fenicsx.components.base import FenicsxComponent


ComponentFactory = Callable[[], FenicsxComponent]
COMPONENT_REGISTRY: dict[str, ComponentFactory] = {}


def register_component(key: str, factory: ComponentFactory) -> None:
    COMPONENT_REGISTRY[key] = factory


def resolve_component_factory(key: str) -> ComponentFactory:
    try:
        return COMPONENT_REGISTRY[key]
    except KeyError as exc:
        raise KeyError(f"unknown fenicsx component {key!r}") from exc
