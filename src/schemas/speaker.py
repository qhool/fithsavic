from __future__ import annotations

from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TuneAnchorPointData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pos: float = Field(ge=0, le=1)
    upper_midi: int = Field(ge=0, le=127)


class CharacteristicTuneData(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    class_: str = Field(validation_alias="class", serialization_alias="class")
    contour: str
    terminal: str
    range_: str = Field(validation_alias="range", serialization_alias="range")
    timing: str
    anchor_points: list[TuneAnchorPointData]
    mood_cluster: str

    @model_validator(mode="after")
    def validate_points(self) -> "CharacteristicTuneData":
        if not self.anchor_points:
            raise ValueError("characteristic tune must contain at least one anchor point")

        positions = [point.pos for point in self.anchor_points]
        if positions != sorted(positions):
            raise ValueError("characteristic tune anchor points must be ordered")
        if positions[0] != 0.0:
            raise ValueError("characteristic tune must start at pos 0.0")
        if positions[-1] != 1.0:
            raise ValueError("characteristic tune must end at pos 1.0")

        return self


class WhistleTimbreData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attack_ms: float | None = Field(default=None, ge=0)
    release_ms: float | None = Field(default=None, ge=0)
    vibrato_cents: float | None = Field(default=None, ge=0)
    vibrato_hz: float | None = Field(default=None, ge=0)


class ClackTimbreData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instrument: str | None = None
    hard_midi: int | None = Field(default=None, ge=0, le=127)
    soft_midi: int | None = Field(default=None, ge=0, le=127)
    gain_db: float | None = None


class RelativePitchMappingData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    offset: float = 0.0
    degree_scale: float = 0.0
    octave_scale: float = 0.0
    alter_scale: float = 0.0
    clamp_min: float | None = None
    clamp_max: float | None = None

    @model_validator(mode="after")
    def validate_clamp(self) -> "RelativePitchMappingData":
        if (
            self.clamp_min is not None
            and self.clamp_max is not None
            and self.clamp_max < self.clamp_min
        ):
            raise ValueError("relative pitch mapping clamp_max must be >= clamp_min")
        return self


class PitchMappingData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shared_tension: RelativePitchMappingData | None = None
    left_tension: RelativePitchMappingData | None = None
    right_tension: RelativePitchMappingData | None = None


class SourceSideMappingData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    medial_adduction: RelativePitchMappingData | None = None
    lateral_abduction: RelativePitchMappingData | None = None


class SourceControlMappingData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shared: SourceSideMappingData | None = None
    left: SourceSideMappingData | None = None
    right: SourceSideMappingData | None = None


class ClackClosureProfileData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speed_scale: float = Field(default=1.0, gt=0)
    hardness_scale: float = Field(default=1.0, gt=0)
    damping_scale: float = Field(default=1.0, gt=0)
    contact_width_ms: float | None = Field(default=None, ge=0)


class ClackProfileData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    soft: ClackClosureProfileData | None = None
    hard: ClackClosureProfileData | None = None
    close: ClackClosureProfileData | None = None


class BreathProfileData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cadence_s: float = Field(default=4.5, gt=0)
    volume: float = Field(default=0.2, ge=0, le=1)
    section_s: float = Field(default=0.18, gt=0)
    nasal_fraction: float = Field(default=0.35, ge=0, le=1)


class AmplifierOrganProfileData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    resonance_hz: float = Field(gt=0)
    bandwidth_hz: float = Field(default=140.0, gt=0)
    gain_db: float = 0.0
    mix: float = Field(default=1.0, ge=0, le=1)


class AcousticProfileData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tract_length_scale: float = Field(default=1.0, gt=0)
    wave_speed_scale: float = Field(default=1.0, gt=0)
    damping_scale: float = Field(default=1.0, gt=0)
    source_gain_db: float = 0.0
    source_position_ratio: float | None = Field(default=None, ge=0, le=1)
    readout_position_ratio: float | None = Field(default=None, ge=0, le=1)
    amplifier_organ: AmplifierOrganProfileData | None = None


class SpeakerData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str | None = None
    channel: int | None = Field(default=None, ge=1, le=16)
    instrument: str | None = None
    base_register_midi: int | None = Field(default=None, ge=0, le=127)
    characteristic_tune: CharacteristicTuneData | None = None
    whistle_timbre: WhistleTimbreData | None = None
    clack_timbre: ClackTimbreData | None = None
    pitch_mapping: PitchMappingData | None = None
    source_control_mapping: SourceControlMappingData | None = None
    clack_profile: ClackProfileData | None = None
    breath_profile: BreathProfileData | None = None
    acoustic_profile: AcousticProfileData | None = None


class SpeakerDefinitionsFileRefData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["external_file"] = "external_file"
    path: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_path(self) -> "SpeakerDefinitionsFileRefData":
        if not self.path.strip():
            raise ValueError("speaker definitions file path must not be blank")
        return self


SpeakerDefinitionsData: TypeAlias = dict[str, SpeakerData] | SpeakerDefinitionsFileRefData


def inline_speakers(
    definitions: SpeakerDefinitionsData | None,
) -> dict[str, SpeakerData] | None:
    if definitions is None or isinstance(definitions, SpeakerDefinitionsFileRefData):
        return None
    return definitions
