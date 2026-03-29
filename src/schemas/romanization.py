from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SyllableData(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    type: Literal["syllable"] = "syllable"
    raw: str = Field(min_length=1)
    onset: Literal["none", "soft", "hard"] = "none"
    contour: Literal["parallel", "converging", "diverging"] = "parallel"
    width_level: int = Field(
        ge=0,
        le=4,
        validation_alias="widthLevel",
        serialization_alias="widthLevel",
    )
    width: Literal["narrow", "small", "medium", "wide", "very_wide"]
    explicit_parallel: bool = Field(
        default=False,
        validation_alias="explicitParallel",
        serialization_alias="explicitParallel",
    )


class WordData(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    type: Literal["word"] = "word"
    raw: str = Field(min_length=1)
    syllables: list[SyllableData]

    @model_validator(mode="after")
    def validate_syllables(self) -> "WordData":
        if not self.syllables:
            raise ValueError("word must contain at least one syllable")
        return self


class MoodClusterData(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    type: Literal["moodCluster"] = "moodCluster"
    raw: str
    bracket_style: Literal["unicode", "ascii"] = Field(
        default="unicode",
        validation_alias="bracketStyle",
        serialization_alias="bracketStyle",
    )
    act: Literal[".", "?", "!", "evaluative"] | None = None
    bias: Literal["+", "-", "0"] | None = None
    force: Literal["~", "^"] | None = None
    knowledge: str | None = None
    discourse: Literal[":", ";", "*"] | None = None


class RomanizedTextData(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    type: Literal["romanizedText"] = "romanizedText"
    words: list[WordData]
    mood: MoodClusterData | None = None


class DialogueLineData(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    type: Literal["dialogueLine"] = "dialogueLine"
    raw: str = Field(min_length=1)
    speaker: str = Field(min_length=1)
    direction: str | None = None
    utterance: RomanizedTextData


class DialogueData(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    type: Literal["dialogue"] = "dialogue"
    metadata: dict[str, Any] | None = None
    lines: list[DialogueLineData]
    source_path: str | None = None
