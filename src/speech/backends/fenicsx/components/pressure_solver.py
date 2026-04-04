from __future__ import annotations

import time

import numpy as np

from src.speech.backends.fenicsx.components.base import ComponentResult, FenicsxComponent
from src.speech.backends.fenicsx.components.tract_model import TractModelState
from src.speech.backends.fenicsx.model import ComponentSpec, InputSpec, OutputSpec


WORKER_PROGRESS_INTERVAL_S = 0.5


class PressureSolverComponent(FenicsxComponent):
    spec = ComponentSpec(
        key="pressure_solver",
        inputs=(
            InputSpec("source", "signal"),
            InputSpec("tract", "tract_state"),
        ),
        outputs=(OutputSpec("pressure", "signal"),),
    )

    def run(self, *, inputs, parameters, runtime) -> ComponentResult:
        del parameters
        source = np.asarray(inputs["source"], dtype=np.float64)
        tract = inputs["tract"]
        if not isinstance(tract, TractModelState):
            raise TypeError("pressure_solver tract input must be a TractModelState")
        dt = 1.0 / runtime.sample_rate
        system = (
            tract.mass / (dt * dt)
            + (tract.damping * tract.mass / dt)
            + (tract.wave_speed * tract.wave_speed * tract.stiffness)
        )
        system_inv = np.linalg.inv(system)
        previous = np.zeros(len(tract.dof_x), dtype=np.float64)
        current = np.zeros(len(tract.dof_x), dtype=np.float64)
        output = np.zeros(len(source), dtype=np.float64)
        alpha = (2.0 * tract.mass / (dt * dt)) + (tract.damping * tract.mass / dt)
        beta = -(tract.mass / (dt * dt))
        total_steps = max(1, len(source))
        started_at = time.monotonic()
        next_progress_at = started_at + WORKER_PROGRESS_INTERVAL_S
        for index, source_sample in enumerate(source):
            rhs = alpha @ current + beta @ previous + source_sample * tract.source_vector
            upcoming = system_inv @ rhs
            output[index] = float(tract.readout_shape @ upcoming)
            previous = current
            current = upcoming
            now = time.monotonic()
            if runtime.progress_callback is not None and now >= next_progress_at:
                completed = index + 1
                runtime.progress_callback(
                    100.0 * completed / total_steps,
                    f"{completed}/{total_steps} steps",
                    "solving",
                )
                while now >= next_progress_at:
                    next_progress_at += WORKER_PROGRESS_INTERVAL_S
        return ComponentResult(
            outputs={"pressure": output},
            metrics={"output_peak_before_radiation": float(np.max(np.abs(output))) if len(output) else 0.0},
        )
