from __future__ import annotations

from typing import Any

import numpy as np

from src.speech.backends.fenicsx.components.base import ComponentResult, FenicsxComponent
from src.speech.backends.fenicsx.model import ComponentSpec, InputSpec, OutputSpec, ParameterSpec


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


def _float_value(parameters: dict[str, Any] | Any, name: str, default_name: str | None = None, default: float = 0.0) -> float:
    if isinstance(parameters, dict):
        value = parameters.get(name)
        if value is None and default_name is not None:
            value = parameters.get(default_name)
        if value is None:
            value = default
        return float(value)
    raise TypeError("parameters must be a mapping")


class RespirationPressureComponent(FenicsxComponent):
    spec = ComponentSpec(
        key="respiration_pressure",
        inputs=(
            InputSpec("air_sac_pressure_drive", "signal"),
            InputSpec("expiratory_drive", "signal"),
            InputSpec("inspiratory_brake", "signal"),
        ),
        parameters=(
            ParameterSpec("air_sac_weight", "scalar"),
            ParameterSpec("expiratory_weight", "scalar"),
            ParameterSpec("inspiratory_brake_weight", "scalar"),
            ParameterSpec("min_value", "scalar"),
            ParameterSpec("max_value", "scalar"),
        ),
        outputs=(OutputSpec("pressure_norm", "signal"),),
    )

    def run(self, *, inputs, parameters, runtime) -> ComponentResult:
        del runtime
        pressure = (
            (_float_value(parameters, "air_sac_weight") * np.asarray(inputs["air_sac_pressure_drive"], dtype=np.float64))
            + (_float_value(parameters, "expiratory_weight") * np.asarray(inputs["expiratory_drive"], dtype=np.float64))
            + (_float_value(parameters, "inspiratory_brake_weight") * np.asarray(inputs["inspiratory_brake"], dtype=np.float64))
        )
        clamped = np.clip(pressure, _float_value(parameters, "min_value"), _float_value(parameters, "max_value"))
        return ComponentResult(
            outputs={"pressure_norm": clamped},
            metrics={
                "mean": float(np.mean(clamped)),
                "peak": float(np.max(clamped)) if len(clamped) else 0.0,
            },
        )


class SigmoidGateComponent(FenicsxComponent):
    spec = ComponentSpec(
        key="sigmoid_gate",
        inputs=(
            InputSpec("positive_control", "signal"),
            InputSpec("negative_control", "signal"),
            InputSpec("bias_control", "signal"),
        ),
        parameters=(
            ParameterSpec("positive_weight", "scalar"),
            ParameterSpec("negative_weight", "scalar"),
            ParameterSpec("bias_control_weight", "scalar"),
            ParameterSpec("offset", "scalar"),
        ),
        outputs=(OutputSpec("gate", "signal"),),
    )

    def run(self, *, inputs, parameters, runtime) -> ComponentResult:
        del runtime
        values = (
            (_float_value(parameters, "positive_weight") * np.asarray(inputs["positive_control"], dtype=np.float64))
            + (_float_value(parameters, "negative_weight") * np.asarray(inputs["negative_control"], dtype=np.float64))
            + (_float_value(parameters, "bias_control_weight") * np.asarray(inputs["bias_control"], dtype=np.float64))
            + _float_value(parameters, "offset")
        )
        gate = _sigmoid(values)
        return ComponentResult(
            outputs={"gate": gate},
            metrics={"peak": float(np.max(gate)) if len(gate) else 0.0},
        )


class MeanAbductionComponent(FenicsxComponent):
    spec = ComponentSpec(
        key="mean_abduction",
        inputs=(
            InputSpec("left", "signal"),
            InputSpec("right", "signal"),
        ),
        outputs=(OutputSpec("mean", "signal"),),
    )

    def run(self, *, inputs, parameters, runtime) -> ComponentResult:
        del parameters, runtime
        mean = 0.5 * (
            np.asarray(inputs["left"], dtype=np.float64)
            + np.asarray(inputs["right"], dtype=np.float64)
        )
        return ComponentResult(outputs={"mean": mean}, metrics={"peak": float(np.max(mean)) if len(mean) else 0.0})


class TongueConstrictionComponent(FenicsxComponent):
    spec = ComponentSpec(
        key="tongue_constriction",
        inputs=(
            InputSpec("tongue_protraction", "signal"),
            InputSpec("tongue_retraction", "signal"),
            InputSpec("tongue_elevation", "signal"),
            InputSpec("tongue_depression", "signal"),
            InputSpec("tongue_arching", "signal"),
            InputSpec("tongue_tip_constriction", "signal"),
            InputSpec("jaw_position", "signal"),
        ),
        parameters=(
            ParameterSpec("tongue_weight", "scalar"),
            ParameterSpec("jaw_weight", "scalar"),
        ),
        outputs=(OutputSpec("constriction", "signal"),),
    )

    def run(self, *, inputs, parameters, runtime) -> ComponentResult:
        del runtime
        tongue_stack = np.stack(
            [
                np.asarray(inputs["tongue_protraction"], dtype=np.float64),
                np.asarray(inputs["tongue_retraction"], dtype=np.float64),
                np.asarray(inputs["tongue_elevation"], dtype=np.float64),
                np.asarray(inputs["tongue_depression"], dtype=np.float64),
                np.asarray(inputs["tongue_arching"], dtype=np.float64),
                np.asarray(inputs["tongue_tip_constriction"], dtype=np.float64),
            ],
            axis=0,
        )
        tongue_mean = np.mean(tongue_stack, axis=0)
        jaw = np.asarray(inputs["jaw_position"], dtype=np.float64)
        constriction = (
            (_float_value(parameters, "tongue_weight") * tongue_mean)
            + (_float_value(parameters, "jaw_weight") * (1.0 - jaw))
        )
        return ComponentResult(
            outputs={"constriction": constriction},
            metrics={"mean": float(np.mean(constriction)) if len(constriction) else 0.0},
        )


class DampingModelComponent(FenicsxComponent):
    spec = ComponentSpec(
        key="damping_model",
        inputs=(
            InputSpec("aperture", "signal"),
            InputSpec("constriction", "signal"),
        ),
        parameters=(
            ParameterSpec("base_damping", "scalar"),
            ParameterSpec("aperture_damping_scale", "scalar"),
            ParameterSpec("constriction_damping_scale", "scalar"),
            ParameterSpec("damping_scale", "scalar", required=False),
            ParameterSpec("default_damping_scale", "scalar"),
        ),
        outputs=(OutputSpec("damping", "scalar"),),
    )

    def run(self, *, inputs, parameters, runtime) -> ComponentResult:
        del runtime
        mean_aperture = float(np.mean(np.asarray(inputs["aperture"], dtype=np.float64)))
        mean_constriction = float(np.mean(np.asarray(inputs["constriction"], dtype=np.float64)))
        damping_scale = _float_value(parameters, "damping_scale", "default_damping_scale", default=1.0)
        damping = damping_scale * (
            _float_value(parameters, "base_damping")
            + (_float_value(parameters, "aperture_damping_scale") * (1.0 - mean_aperture))
            + (_float_value(parameters, "constriction_damping_scale") * mean_constriction)
        )
        return ComponentResult(outputs={"damping": damping}, metrics={"damping": float(damping)})


class GaussianShapeComponent(FenicsxComponent):
    spec = ComponentSpec(
        key="gaussian_shape",
        inputs=(
            InputSpec("positions", "vector"),
            InputSpec("tract_length_m", "scalar"),
            InputSpec("num_cells", "scalar"),
        ),
        parameters=(
            ParameterSpec("default_position_ratio", "scalar"),
            ParameterSpec("override_position_ratio", "scalar", required=False),
            ParameterSpec("width_cells_floor", "scalar"),
            ParameterSpec("width_cell_divisor", "scalar"),
            ParameterSpec("width_min_ratio", "scalar"),
        ),
        outputs=(
            OutputSpec("shape", "vector"),
            OutputSpec("center_m", "scalar"),
            OutputSpec("width_m", "scalar"),
        ),
    )

    def run(self, *, inputs, parameters, runtime) -> ComponentResult:
        del runtime
        positions = np.asarray(inputs["positions"], dtype=np.float64)
        tract_length_m = float(inputs["tract_length_m"])
        num_cells = float(inputs["num_cells"])
        position_ratio = _float_value(parameters, "override_position_ratio", "default_position_ratio")
        width_floor = _float_value(parameters, "width_cells_floor")
        width_divisor = _float_value(parameters, "width_cell_divisor")
        width_min_ratio = _float_value(parameters, "width_min_ratio")
        center = tract_length_m * position_ratio
        width = max(
            tract_length_m / max(width_floor, num_cells / max(width_divisor, 1e-9)),
            tract_length_m * width_min_ratio,
        )
        shape = np.exp(-((positions - center) / width) ** 2)
        return ComponentResult(
            outputs={"shape": shape, "center_m": center, "width_m": width},
            metrics={"center_m": float(center), "width_m": float(width)},
        )


class MatrixVectorProductComponent(FenicsxComponent):
    spec = ComponentSpec(
        key="matrix_vector_product",
        inputs=(
            InputSpec("matrix", "matrix"),
            InputSpec("vector", "vector"),
        ),
        outputs=(OutputSpec("product", "vector"),),
    )

    def run(self, *, inputs, parameters, runtime) -> ComponentResult:
        del parameters, runtime
        matrix = np.asarray(inputs["matrix"], dtype=np.float64)
        vector = np.asarray(inputs["vector"], dtype=np.float64)
        product = matrix @ vector
        return ComponentResult(
            outputs={"product": product},
            metrics={"peak": float(np.max(np.abs(product))) if len(product) else 0.0},
        )


class ScaleVectorComponent(FenicsxComponent):
    spec = ComponentSpec(
        key="scale_vector",
        inputs=(
            InputSpec("vector", "vector"),
            InputSpec("multiplier", "scalar"),
        ),
        parameters=(ParameterSpec("base_scale", "scalar"),),
        outputs=(OutputSpec("scaled", "vector"),),
    )

    def run(self, *, inputs, parameters, runtime) -> ComponentResult:
        del runtime
        vector = np.asarray(inputs["vector"], dtype=np.float64)
        scale = _float_value(parameters, "base_scale") * float(inputs["multiplier"])
        scaled = scale * vector
        return ComponentResult(
            outputs={"scaled": scaled},
            metrics={"peak": float(np.max(np.abs(scaled))) if len(scaled) else 0.0},
        )


class NormalizeVectorComponent(FenicsxComponent):
    spec = ComponentSpec(
        key="normalize_vector",
        inputs=(InputSpec("vector", "vector"),),
        parameters=(ParameterSpec("epsilon", "scalar"),),
        outputs=(OutputSpec("normalized", "vector"),),
    )

    def run(self, *, inputs, parameters, runtime) -> ComponentResult:
        del runtime
        vector = np.asarray(inputs["vector"], dtype=np.float64)
        normalized = vector / max(float(np.sum(vector)), _float_value(parameters, "epsilon"))
        return ComponentResult(
            outputs={"normalized": normalized},
            metrics={"sum": float(np.sum(normalized)) if len(normalized) else 0.0},
        )


class DbToGainComponent(FenicsxComponent):
    spec = ComponentSpec(
        key="db_to_gain",
        parameters=(
            ParameterSpec("gain_db", "scalar", required=False),
            ParameterSpec("default_gain_db", "scalar"),
        ),
        outputs=(OutputSpec("gain", "scalar"),),
    )

    def run(self, *, inputs, parameters, runtime) -> ComponentResult:
        del inputs, runtime
        gain_db = _float_value(parameters, "gain_db", "default_gain_db", default=0.0)
        gain = 10.0 ** (gain_db / 20.0)
        return ComponentResult(outputs={"gain": gain}, metrics={"gain": float(gain)})
