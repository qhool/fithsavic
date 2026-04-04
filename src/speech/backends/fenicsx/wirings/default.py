from __future__ import annotations

from src.speech.backends.fenicsx.model import (
    BindingRef,
    ComponentInstanceDefinition,
    WiringDefinition,
)
from src.speech.backends.fenicsx.wirings.registry import register_wiring


def _signal(path: str) -> BindingRef:
    return BindingRef("signal", path)


def _events(path: str) -> BindingRef:
    return BindingRef("event_stream", path)


def _component(path: str) -> BindingRef:
    return BindingRef("component_output", path)


def _speaker(path: str) -> BindingRef:
    return BindingRef("speaker_field", path)


def _config(path: str) -> BindingRef:
    return BindingRef("config_value", path)


DEFAULT_WIRING = WiringDefinition(
    key="default",
    components=(
        ComponentInstanceDefinition(
            name="pressure_norm",
            component_key="respiration_pressure",
            input_bindings={
                "air_sac_pressure_drive": _signal("respiration.air_sac_pressure_drive"),
                "expiratory_drive": _signal("respiration.expiratory_drive"),
                "inspiratory_brake": _signal("respiration.inspiratory_brake"),
            },
            parameter_bindings={
                "air_sac_weight": _config("respiration_pressure.air_sac_weight"),
                "expiratory_weight": _config("respiration_pressure.expiratory_weight"),
                "inspiratory_brake_weight": _config("respiration_pressure.inspiratory_brake_weight"),
                "min_value": _config("respiration_pressure.min_value"),
                "max_value": _config("respiration_pressure.max_value"),
            },
        ),
        ComponentInstanceDefinition(
            name="left_gate",
            component_key="sigmoid_gate",
            input_bindings={
                "positive_control": _signal("syrinx_left.medial_adduction"),
                "negative_control": _signal("syrinx_left.lateral_abduction"),
                "bias_control": _component("pressure_norm.pressure_norm"),
            },
            parameter_bindings={
                "positive_weight": _config("left_gate.adduction_weight"),
                "negative_weight": _config("left_gate.abduction_weight"),
                "bias_control_weight": _config("left_gate.pressure_weight"),
                "offset": _config("left_gate.offset"),
            },
        ),
        ComponentInstanceDefinition(
            name="right_gate",
            component_key="sigmoid_gate",
            input_bindings={
                "positive_control": _signal("syrinx_right.medial_adduction"),
                "negative_control": _signal("syrinx_right.lateral_abduction"),
                "bias_control": _component("pressure_norm.pressure_norm"),
            },
            parameter_bindings={
                "positive_weight": _config("right_gate.adduction_weight"),
                "negative_weight": _config("right_gate.abduction_weight"),
                "bias_control_weight": _config("right_gate.pressure_weight"),
                "offset": _config("right_gate.offset"),
            },
        ),
        ComponentInstanceDefinition(
            name="mean_abduction",
            component_key="mean_abduction",
            input_bindings={
                "left": _signal("syrinx_left.lateral_abduction"),
                "right": _signal("syrinx_right.lateral_abduction"),
            },
        ),
        ComponentInstanceDefinition(
            name="noise_gate",
            component_key="sigmoid_gate",
            input_bindings={
                "positive_control": _component("mean_abduction.mean"),
                "negative_control": _signal("upper_tract.laryngeal_aperture"),
                "bias_control": _component("pressure_norm.pressure_norm"),
            },
            parameter_bindings={
                "positive_weight": _config("noise_gate.abduction_weight"),
                "negative_weight": _config("noise_gate.aperture_weight"),
                "bias_control_weight": _config("noise_gate.pressure_weight"),
                "offset": _config("noise_gate.offset"),
            },
        ),
        ComponentInstanceDefinition(
            name="constriction",
            component_key="tongue_constriction",
            input_bindings={
                "tongue_protraction": _signal("tongue.protraction"),
                "tongue_retraction": _signal("tongue.retraction"),
                "tongue_elevation": _signal("tongue.elevation"),
                "tongue_depression": _signal("tongue.depression"),
                "tongue_arching": _signal("tongue.arching"),
                "tongue_tip_constriction": _signal("tongue.tip_constriction"),
                "jaw_position": _signal("jaw.position"),
            },
            parameter_bindings={
                "tongue_weight": _config("constriction.tongue_weight"),
                "jaw_weight": _config("constriction.jaw_weight"),
            },
        ),
        ComponentInstanceDefinition(
            name="tone",
            component_key="tone_source",
            input_bindings={
                "pressure_norm": _component("pressure_norm.pressure_norm"),
                "left_tension": _signal("syrinx_left.labial_tension"),
                "right_tension": _signal("syrinx_right.labial_tension"),
                "left_gate": _component("left_gate.gate"),
                "right_gate": _component("right_gate.gate"),
            },
            parameter_bindings={
                "base_register_midi": _speaker("base_register_midi"),
                "whistle_vibrato_cents": _speaker("whistle_timbre.vibrato_cents"),
                "tension_to_frequency_exponent": _config("tone.tension_to_frequency_exponent"),
                "amplitude_scale": _config("tone.amplitude_scale"),
                "whistle_gain_base": _config("tone.whistle_gain_base"),
                "whistle_gain_cents_divisor": _config("tone.whistle_gain_cents_divisor"),
                "whistle_gain_max_bonus": _config("tone.whistle_gain_max_bonus"),
            },
        ),
        ComponentInstanceDefinition(
            name="noise",
            component_key="noise_source",
            input_bindings={
                "pressure_norm": _component("pressure_norm.pressure_norm"),
                "noise_gate": _component("noise_gate.gate"),
            },
            parameter_bindings={
                "amplitude_scale": _config("noise.amplitude_scale"),
            },
        ),
        ComponentInstanceDefinition(
            name="clack",
            component_key="clack_source",
            input_bindings={"clacks": _events("clacks")},
            parameter_bindings={
                "clack_gain_db": _speaker("clack_timbre.gain_db"),
                "default_clack_gain_db": _config("clack.default_gain_db"),
                "hardness_scale": _speaker("clack_profile.hard.hardness_scale"),
                "default_hardness_scale": _config("clack.default_hardness_scale"),
                "soft_width_ms": _speaker("clack_profile.soft.contact_width_ms"),
                "default_soft_width_ms": _config("clack.default_soft_width_ms"),
                "hard_width_ms": _speaker("clack_profile.hard.contact_width_ms"),
                "default_hard_width_ms": _config("clack.default_hard_width_ms"),
                "soft_damping_scale": _speaker("clack_profile.soft.damping_scale"),
                "default_soft_damping_scale": _config("clack.default_soft_damping_scale"),
                "hard_damping_scale": _speaker("clack_profile.hard.damping_scale"),
                "default_hard_damping_scale": _config("clack.default_hard_damping_scale"),
            },
        ),
        ComponentInstanceDefinition(
            name="breath",
            component_key="breath_source",
            input_bindings={"breaths": _events("breaths")},
            parameter_bindings={
                "default_nasal_fraction": _config("breath.default_nasal_fraction"),
                "mouth_highpass_alpha": _config("breath.mouth_highpass_alpha"),
                "nose_lowpass_alpha": _config("breath.nose_lowpass_alpha"),
                "nasal_noise_scale": _config("breath.nasal_noise_scale"),
            },
        ),
        ComponentInstanceDefinition(
            name="excitation",
            component_key="excitation_mixer",
            input_bindings={
                "tone": _component("tone.tone"),
                "noise": _component("noise.noise"),
                "clack": _component("clack.clack"),
                "breath": _component("breath.breath"),
            },
        ),
        ComponentInstanceDefinition(
            name="source_gain_scale",
            component_key="db_to_gain",
            parameter_bindings={
                "gain_db": _speaker("acoustic_profile.source_gain_db"),
                "default_gain_db": _config("tract.default_source_gain_db"),
            },
        ),
        ComponentInstanceDefinition(
            name="tract_geometry",
            component_key="tract_geometry",
            parameter_bindings={
                "tract_length_m": _config("tract.tract_length_m"),
                "num_cells": _config("tract.num_cells"),
                "wave_speed_m_per_s": _config("tract.wave_speed_m_per_s"),
                "tract_length_scale": _speaker("acoustic_profile.tract_length_scale"),
                "default_tract_length_scale": _config("tract.default_tract_length_scale"),
                "wave_speed_scale": _speaker("acoustic_profile.wave_speed_scale"),
                "default_wave_speed_scale": _config("tract.default_wave_speed_scale"),
            },
        ),
        ComponentInstanceDefinition(
            name="source_shape",
            component_key="gaussian_shape",
            input_bindings={
                "positions": _component("tract_geometry.dof_x"),
                "tract_length_m": _component("tract_geometry.tract_length_m"),
                "num_cells": _component("tract_geometry.num_cells"),
            },
            parameter_bindings={
                "default_position_ratio": _config("tract.source_position_ratio"),
                "override_position_ratio": _speaker("acoustic_profile.source_position_ratio"),
                "width_cells_floor": _config("tract.source_width_cells_floor"),
                "width_cell_divisor": _config("tract.source_width_cell_divisor"),
                "width_min_ratio": _config("tract.source_width_min_ratio"),
            },
        ),
        ComponentInstanceDefinition(
            name="source_projection",
            component_key="matrix_vector_product",
            input_bindings={
                "matrix": _component("tract_geometry.mass"),
                "vector": _component("source_shape.shape"),
            },
        ),
        ComponentInstanceDefinition(
            name="source_vector",
            component_key="scale_vector",
            input_bindings={
                "vector": _component("source_projection.product"),
                "multiplier": _component("source_gain_scale.gain"),
            },
            parameter_bindings={
                "base_scale": _config("tract.source_gain"),
            },
        ),
        ComponentInstanceDefinition(
            name="readout_shape",
            component_key="gaussian_shape",
            input_bindings={
                "positions": _component("tract_geometry.dof_x"),
                "tract_length_m": _component("tract_geometry.tract_length_m"),
                "num_cells": _component("tract_geometry.num_cells"),
            },
            parameter_bindings={
                "default_position_ratio": _config("tract.readout_position_ratio"),
                "override_position_ratio": _speaker("acoustic_profile.readout_position_ratio"),
                "width_cells_floor": _config("tract.readout_width_cells_floor"),
                "width_cell_divisor": _config("tract.readout_width_cell_divisor"),
                "width_min_ratio": _config("tract.readout_width_min_ratio"),
            },
        ),
        ComponentInstanceDefinition(
            name="readout_shape_normalized",
            component_key="normalize_vector",
            input_bindings={
                "vector": _component("readout_shape.shape"),
            },
            parameter_bindings={
                "epsilon": _config("tract.normalization_epsilon"),
            },
        ),
        ComponentInstanceDefinition(
            name="damping",
            component_key="damping_model",
            input_bindings={
                "aperture": _signal("upper_tract.laryngeal_aperture"),
                "constriction": _component("constriction.constriction"),
            },
            parameter_bindings={
                "base_damping": _config("tract.base_damping"),
                "aperture_damping_scale": _config("tract.aperture_damping_scale"),
                "constriction_damping_scale": _config("tract.constriction_damping_scale"),
                "damping_scale": _speaker("acoustic_profile.damping_scale"),
                "default_damping_scale": _config("tract.default_damping_scale"),
            },
        ),
        ComponentInstanceDefinition(
            name="tract_state",
            component_key="tract_state_assembler",
            input_bindings={
                "mass": _component("tract_geometry.mass"),
                "stiffness": _component("tract_geometry.stiffness"),
                "dof_x": _component("tract_geometry.dof_x"),
                "damping": _component("damping.damping"),
                "source_vector": _component("source_vector.scaled"),
                "readout_shape": _component("readout_shape_normalized.normalized"),
                "wave_speed": _component("tract_geometry.wave_speed"),
            },
        ),
        ComponentInstanceDefinition(
            name="pressure",
            component_key="pressure_solver",
            input_bindings={
                "source": _component("excitation.source"),
                "tract": _component("tract_state.tract"),
            },
        ),
        ComponentInstanceDefinition(
            name="audio",
            component_key="audio_postprocessor",
            input_bindings={
                "pressure": _component("pressure.pressure"),
            },
            parameter_bindings={
                "amplifier_organ": _speaker("acoustic_profile.amplifier_organ"),
                "normalize_target_peak": _config("postprocess.normalize_target_peak"),
                "default_amplifier_bandwidth_hz": _config("postprocess.default_amplifier_bandwidth_hz"),
                "default_amplifier_gain_db": _config("postprocess.default_amplifier_gain_db"),
                "default_amplifier_mix": _config("postprocess.default_amplifier_mix"),
            },
        ),
    ),
)


register_wiring(DEFAULT_WIRING)
