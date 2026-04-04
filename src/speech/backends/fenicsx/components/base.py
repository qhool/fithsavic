from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

from src.speech.backends.fenicsx.model import ComponentSpec


@dataclass(frozen=True)
class ComponentRuntimeContext:
    sample_rate: int
    seed: int
    payload: dict[str, object]
    progress_callback: Callable[[float, str, str], None] | None = None


@dataclass(frozen=True)
class ComponentResult:
    outputs: Mapping[str, Any]
    metrics: Mapping[str, float] = field(default_factory=dict)


class FenicsxComponent:
    spec: ComponentSpec

    def run(
        self,
        *,
        inputs: Mapping[str, Any],
        parameters: Mapping[str, Any],
        runtime: ComponentRuntimeContext,
    ) -> ComponentResult:
        raise NotImplementedError
