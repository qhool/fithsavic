from __future__ import annotations

from typing import Annotated, TypeAlias

from pydantic import AfterValidator, Field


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
