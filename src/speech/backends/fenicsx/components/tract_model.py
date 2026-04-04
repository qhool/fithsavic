from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    from dolfinx import fem, mesh
except ImportError:
    fem = None
    mesh = None

try:
    from mpi4py import MPI
except ImportError:
    MPI = None

try:
    import ufl
except ImportError:
    ufl = None

try:
    from dolfinx.fem import petsc as fem_petsc
except ImportError:
    fem_petsc = None

from src.speech.backends.fenicsx.components.base import ComponentResult, FenicsxComponent
from src.speech.backends.fenicsx.model import ComponentSpec, InputSpec, OutputSpec, ParameterSpec


def _assemble_matrix(form):
    if fem is None:
        raise ImportError("dolfinx is required for the default FEniCSx tract model")
    if hasattr(fem, "petsc"):
        return fem.petsc.assemble_matrix(form)
    if fem_petsc is not None:
        return fem_petsc.assemble_matrix(form)
    if hasattr(fem, "assemble_matrix"):
        return fem.assemble_matrix(form)
    raise AttributeError("dolfinx.fem does not expose an assemble_matrix API compatible with this worker")


def _float_param(parameters: dict[str, Any], name: str, fallback_name: str | None = None, default: float = 0.0) -> float:
    value = parameters.get(name)
    if value is None and fallback_name is not None:
        value = parameters.get(fallback_name)
    if value is None:
        value = default
    return float(value)


@dataclass(frozen=True)
class TractModelState:
    mass: np.ndarray
    stiffness: np.ndarray
    dof_x: np.ndarray
    damping: float
    source_vector: np.ndarray
    readout_shape: np.ndarray
    wave_speed: float


class TractGeometryComponent(FenicsxComponent):
    spec = ComponentSpec(
        key="tract_geometry",
        parameters=(
            ParameterSpec("tract_length_m", "scalar"),
            ParameterSpec("num_cells", "scalar"),
            ParameterSpec("wave_speed_m_per_s", "scalar"),
            ParameterSpec("tract_length_scale", "scalar", required=False),
            ParameterSpec("default_tract_length_scale", "scalar"),
            ParameterSpec("wave_speed_scale", "scalar", required=False),
            ParameterSpec("default_wave_speed_scale", "scalar"),
        ),
        outputs=(
            OutputSpec("mass", "matrix"),
            OutputSpec("stiffness", "matrix"),
            OutputSpec("dof_x", "vector"),
            OutputSpec("tract_length_m", "scalar"),
            OutputSpec("num_cells", "scalar"),
            OutputSpec("wave_speed", "scalar"),
        ),
    )

    def run(self, *, inputs, parameters, runtime) -> ComponentResult:
        del inputs, runtime
        if mesh is None or fem is None or MPI is None or ufl is None:
            raise ImportError("dolfinx, mpi4py, and ufl are required for the default FEniCSx tract model")
        tract_length_m = _float_param(
            parameters,
            "tract_length_scale",
            "default_tract_length_scale",
            default=1.0,
        ) * _float_param(parameters, "tract_length_m")
        num_cells = int(float(parameters["num_cells"]))
        wave_speed = _float_param(
            parameters,
            "wave_speed_scale",
            "default_wave_speed_scale",
            default=1.0,
        ) * _float_param(parameters, "wave_speed_m_per_s")

        domain = mesh.create_interval(MPI.COMM_SELF, num_cells, [0.0, tract_length_m])
        space = fem.functionspace(domain, ("Lagrange", 1))
        trial = ufl.TrialFunction(space)
        test = ufl.TestFunction(space)
        mass = _assemble_matrix(fem.form(trial * test * ufl.dx))
        mass.assemble()
        stiffness = _assemble_matrix(fem.form(ufl.inner(ufl.grad(trial), ufl.grad(test)) * ufl.dx))
        stiffness.assemble()
        mass_dense = mass.convert("dense").getDenseArray().copy()
        stiffness_dense = stiffness.convert("dense").getDenseArray().copy()
        dof_x = space.tabulate_dof_coordinates()[:, 0].copy()

        return ComponentResult(
            outputs={
                "mass": mass_dense,
                "stiffness": stiffness_dense,
                "dof_x": dof_x,
                "tract_length_m": tract_length_m,
                "num_cells": float(num_cells),
                "wave_speed": wave_speed,
            },
            metrics={
                "tract_length_m": float(tract_length_m),
                "num_cells": float(num_cells),
                "wave_speed_m_per_s": float(wave_speed),
            },
        )


class TractStateAssemblerComponent(FenicsxComponent):
    spec = ComponentSpec(
        key="tract_state_assembler",
        inputs=(
            InputSpec("mass", "matrix"),
            InputSpec("stiffness", "matrix"),
            InputSpec("dof_x", "vector"),
            InputSpec("damping", "scalar"),
            InputSpec("source_vector", "vector"),
            InputSpec("readout_shape", "vector"),
            InputSpec("wave_speed", "scalar"),
        ),
        outputs=(OutputSpec("tract", "tract_state"),),
    )

    def run(self, *, inputs, parameters, runtime) -> ComponentResult:
        del parameters, runtime
        tract = TractModelState(
            mass=np.asarray(inputs["mass"], dtype=np.float64),
            stiffness=np.asarray(inputs["stiffness"], dtype=np.float64),
            dof_x=np.asarray(inputs["dof_x"], dtype=np.float64),
            damping=float(inputs["damping"]),
            source_vector=np.asarray(inputs["source_vector"], dtype=np.float64),
            readout_shape=np.asarray(inputs["readout_shape"], dtype=np.float64),
            wave_speed=float(inputs["wave_speed"]),
        )
        return ComponentResult(outputs={"tract": tract}, metrics={"damping": float(tract.damping)})
