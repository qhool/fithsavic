from __future__ import annotations

from typing import Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Speaker(BaseModel):
    """
    Speaker metadata only.
    No MIDI, Hz, or physical-model parameters.
    """
    model_config = ConfigDict(extra="forbid")

    id: str
    name: str | None = None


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
