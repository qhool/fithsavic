from __future__ import annotations

from typing import Annotated, TypeAlias

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator


Piece: TypeAlias = float | str
Segment = tuple[Annotated[float, Field(ge=0)], Piece]
RawSignal: TypeAlias = Piece | list[Segment]


def validate_signal(value: RawSignal) -> RawSignal:
    if not isinstance(value, list):
        return value

    if not value:
        raise ValueError("piecewise signal must not be empty")

    starts = [seg[0] for seg in value]
    if starts != sorted(starts):
        raise ValueError("segment times must be increasing")

    if len(set(starts)) != len(starts):
        raise ValueError("duplicate segment start times are not allowed")

    if starts[0] < 0:
        raise ValueError("segment start times must be >= 0")

    return value


Signal = Annotated[RawSignal, AfterValidator(validate_signal)]


class FunctionDef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    args: list[str]
    expr: str

    @model_validator(mode="after")
    def validate_args(self) -> "FunctionDef":
        if len(set(self.args)) != len(self.args):
            raise ValueError("function args must be unique")
        return self


class ExpressionContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expression_language: str = "fvmath-1"
    constants: dict[str, float] = Field(default_factory=dict)
    variables: dict[str, float] = Field(default_factory=dict)
    functions: dict[str, FunctionDef] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_language(self) -> "ExpressionContext":
        if self.expression_language != "fvmath-1":
            raise ValueError("expression_context.expression_language must be 'fvmath-1'")
        return self
