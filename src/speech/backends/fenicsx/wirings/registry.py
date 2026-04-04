from __future__ import annotations

from src.speech.backends.fenicsx.model import WiringDefinition


WIRING_REGISTRY: dict[str, WiringDefinition] = {}


def register_wiring(wiring: WiringDefinition) -> None:
    WIRING_REGISTRY[wiring.key] = wiring


def resolve_wiring(key: str) -> WiringDefinition:
    try:
        return WIRING_REGISTRY[key]
    except KeyError as exc:
        raise KeyError(f"unknown fenicsx wiring {key!r}") from exc
