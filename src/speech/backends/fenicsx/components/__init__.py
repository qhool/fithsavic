from src.speech.backends.fenicsx.components.base import ComponentResult, ComponentRuntimeContext, FenicsxComponent
from src.speech.backends.fenicsx.components.registry import COMPONENT_REGISTRY, register_component, resolve_component_factory


def register_default_components() -> None:
    from src.speech.backends.fenicsx.components.audio_postprocessor import AudioPostprocessorComponent
    from src.speech.backends.fenicsx.components.breath_source import BreathSourceComponent
    from src.speech.backends.fenicsx.components.clack_source import ClackSourceComponent
    from src.speech.backends.fenicsx.components.excitation_mixer import ExcitationMixerComponent
    from src.speech.backends.fenicsx.components.noise_source import NoiseSourceComponent
    from src.speech.backends.fenicsx.components.pressure_solver import PressureSolverComponent
    from src.speech.backends.fenicsx.components.tone_source import ToneSourceComponent
    from src.speech.backends.fenicsx.components.tract_model import TractGeometryComponent, TractStateAssemblerComponent
    from src.speech.backends.fenicsx.components.utilities import (
        DampingModelComponent,
        DbToGainComponent,
        GaussianShapeComponent,
        MatrixVectorProductComponent,
        MeanAbductionComponent,
        NormalizeVectorComponent,
        RespirationPressureComponent,
        ScaleVectorComponent,
        SigmoidGateComponent,
        TongueConstrictionComponent,
    )

    defaults = {
        "respiration_pressure": RespirationPressureComponent,
        "sigmoid_gate": SigmoidGateComponent,
        "mean_abduction": MeanAbductionComponent,
        "tongue_constriction": TongueConstrictionComponent,
        "damping_model": DampingModelComponent,
        "db_to_gain": DbToGainComponent,
        "gaussian_shape": GaussianShapeComponent,
        "matrix_vector_product": MatrixVectorProductComponent,
        "scale_vector": ScaleVectorComponent,
        "normalize_vector": NormalizeVectorComponent,
        "tone_source": ToneSourceComponent,
        "noise_source": NoiseSourceComponent,
        "clack_source": ClackSourceComponent,
        "breath_source": BreathSourceComponent,
        "excitation_mixer": ExcitationMixerComponent,
        "tract_geometry": TractGeometryComponent,
        "tract_state_assembler": TractStateAssemblerComponent,
        "pressure_solver": PressureSolverComponent,
        "audio_postprocessor": AudioPostprocessorComponent,
    }
    for key, factory in defaults.items():
        register_component(key, factory)


__all__ = [
    "COMPONENT_REGISTRY",
    "ComponentResult",
    "ComponentRuntimeContext",
    "FenicsxComponent",
    "register_component",
    "register_default_components",
    "resolve_component_factory",
]
