from __future__ import annotations

import numpy as np

from src.speech.backends.fenicsx.components.base import ComponentResult, FenicsxComponent
from src.speech.backends.fenicsx.model import ComponentSpec, InputSpec, OutputSpec


class ExcitationMixerComponent(FenicsxComponent):
    spec = ComponentSpec(
        key="excitation_mixer",
        inputs=(
            InputSpec("tone", "signal"),
            InputSpec("noise", "signal"),
            InputSpec("clack", "signal"),
            InputSpec("breath", "signal"),
        ),
        outputs=(OutputSpec("source", "signal"),),
    )

    def run(self, *, inputs, parameters, runtime) -> ComponentResult:
        del parameters, runtime
        signal = np.zeros(len(np.asarray(inputs["tone"], dtype=np.float64)), dtype=np.float64)
        metrics: dict[str, float] = {}
        for name in ("tone", "noise", "clack", "breath"):
            part = np.asarray(inputs[name], dtype=np.float64)
            signal += part
            metrics[f"{name}_peak"] = float(np.max(np.abs(part))) if len(part) else 0.0
        metrics["mixed_peak"] = float(np.max(np.abs(signal))) if len(signal) else 0.0
        return ComponentResult(outputs={"source": signal}, metrics=metrics)
