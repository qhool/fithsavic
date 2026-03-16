from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.common import Signal


class FunctionDef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    args: list[str]
    expr: str

    @model_validator(mode="after")
    def validate_args(self) -> "FunctionDef":
        if len(set(self.args)) != len(self.args):
            raise ValueError("function args must be unique")
        return self


class Globals(BaseModel):
    model_config = ConfigDict(extra="forbid")

    constants: dict[str, float] = Field(default_factory=dict)
    variables: dict[str, float] = Field(default_factory=dict)
    functions: dict[str, FunctionDef] = Field(default_factory=dict)


class Respiration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    air_sac_pressure_drive: Signal
    expiratory_drive: Signal
    inspiratory_brake: Signal


class SyrinxSide(BaseModel):
    model_config = ConfigDict(extra="forbid")

    labial_tension: Signal
    medial_adduction: Signal
    lateral_abduction: Signal


class UpperTract(BaseModel):
    model_config = ConfigDict(extra="forbid")

    laryngeal_aperture: Signal


class Tongue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protraction: Signal
    retraction: Signal
    elevation: Signal
    depression: Signal
    arching: Signal
    tip_constriction: Signal


class ClackEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    t: Annotated[float, Field(ge=0)]
    closure_drive: Annotated[float, Field(ge=0, le=1)]


class Jaw(BaseModel):
    model_config = ConfigDict(extra="forbid")

    position: Signal
    clacks: list[ClackEvent]


class Channels(BaseModel):
    model_config = ConfigDict(extra="forbid")

    respiration: Respiration
    syrinx_left: SyrinxSide
    syrinx_right: SyrinxSide
    upper_tract: UpperTract
    tongue: Tongue
    jaw: Jaw


class Meta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time_unit: str = "s"
    value_domain: str = "normalized"
    value_range: tuple[float, float] = (0.0, 1.0)
    expression_language: str = "fvmath-1"

    @model_validator(mode="after")
    def validate_fixed_values(self) -> "Meta":
        if self.time_unit != "s":
            raise ValueError("meta.time_unit must be 's'")
        if self.value_domain != "normalized":
            raise ValueError("meta.value_domain must be 'normalized'")
        if self.value_range != (0.0, 1.0):
            raise ValueError("meta.value_range must be [0.0, 1.0]")
        if self.expression_language != "fvmath-1":
            raise ValueError("meta.expression_language must be 'fvmath-1'")
        return self


class VocalMotorControl(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: str = "fither-vocal-motor-control-v1"
    meta: Meta
    channels: Channels
    globals: Globals = Field(default_factory=Globals)

    @model_validator(mode="after")
    def validate_format(self) -> "VocalMotorControl":
        if self.format != "fither-vocal-motor-control-v1":
            raise ValueError("format must be 'fither-vocal-motor-control-v1'")
        return self
