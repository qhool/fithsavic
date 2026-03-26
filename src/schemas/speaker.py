from __future__ import annotations

from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TuneAnchorPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pos: float = Field(ge=0, le=1)
    upper_midi: int = Field(ge=0, le=127)


class CharacteristicTune(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    class_: str = Field(validation_alias="class", serialization_alias="class")
    contour: str
    terminal: str
    range_: str = Field(validation_alias="range", serialization_alias="range")
    timing: str
    anchor_points: list[TuneAnchorPoint]
    mood_cluster: str

    @model_validator(mode="after")
    def validate_points(self) -> "CharacteristicTune":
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


class WhistleTimbre(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attack_ms: float | None = Field(default=None, ge=0)
    release_ms: float | None = Field(default=None, ge=0)
    vibrato_cents: float | None = Field(default=None, ge=0)
    vibrato_hz: float | None = Field(default=None, ge=0)


class ClackTimbre(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instrument: str | None = None
    hard_midi: int | None = Field(default=None, ge=0, le=127)
    soft_midi: int | None = Field(default=None, ge=0, le=127)
    gain_db: float | None = None


class RelativePitchMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")

    offset: float = 0.0
    degree_scale: float = 0.0
    octave_scale: float = 0.0
    alter_scale: float = 0.0
    clamp_min: float | None = None
    clamp_max: float | None = None

    @model_validator(mode="after")
    def validate_clamp(self) -> "RelativePitchMapping":
        if (
            self.clamp_min is not None
            and self.clamp_max is not None
            and self.clamp_max < self.clamp_min
        ):
            raise ValueError("relative pitch mapping clamp_max must be >= clamp_min")
        return self


class PitchMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shared_tension: RelativePitchMapping | None = None
    left_tension: RelativePitchMapping | None = None
    right_tension: RelativePitchMapping | None = None


class SourceSideMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")

    medial_adduction: RelativePitchMapping | None = None
    lateral_abduction: RelativePitchMapping | None = None


class SourceControlMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shared: SourceSideMapping | None = None
    left: SourceSideMapping | None = None
    right: SourceSideMapping | None = None


class ClackClosureProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    speed_scale: float = Field(default=1.0, gt=0)
    hardness_scale: float = Field(default=1.0, gt=0)
    damping_scale: float = Field(default=1.0, gt=0)
    contact_width_ms: float | None = Field(default=None, ge=0)


class ClackProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    soft: ClackClosureProfile | None = None
    hard: ClackClosureProfile | None = None
    close: ClackClosureProfile | None = None


class Speaker(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str | None = None
    channel: int | None = Field(default=None, ge=1, le=16)
    instrument: str | None = None
    base_register_midi: int | None = Field(default=None, ge=0, le=127)
    characteristic_tune: CharacteristicTune | None = None
    whistle_timbre: WhistleTimbre | None = None
    clack_timbre: ClackTimbre | None = None
    pitch_mapping: PitchMapping | None = None
    source_control_mapping: SourceControlMapping | None = None
    clack_profile: ClackProfile | None = None


class SpeakerDefinitionsFileRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["external_file"] = "external_file"
    path: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_path(self) -> "SpeakerDefinitionsFileRef":
        if not self.path.strip():
            raise ValueError("speaker definitions file path must not be blank")
        return self


SpeakerDefinitions: TypeAlias = dict[str, Speaker] | SpeakerDefinitionsFileRef


def inline_speakers(
    definitions: SpeakerDefinitions | None,
) -> dict[str, Speaker] | None:
    if definitions is None or isinstance(definitions, SpeakerDefinitionsFileRef):
        return None
    return definitions
