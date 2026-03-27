from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.common import (
    CommonChunkData,
    ExplicitSubtitleGroupData,
    ExplicitTokenizedLineData,
    ExpressionContextData,
    SignalData,
    SubtitleBlockData,
    SubtitleGroupData,
    TokenSpanData,
    WordSubtitleGroupData,
    WordTokenizedLineData,
)
from src.schemas.speaker import SpeakerData, SpeakerDefinitionsData, inline_speakers


class ExpressionChannel(str, Enum):
    VOLUME = "volume"
    BRIGHTNESS = "brightness"
    NOISINESS = "noisiness"
    ROUGHNESS = "roughness"
    COLOR = "color"


class ExpressionCurveData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    channel: ExpressionChannel
    signal: SignalData


# -----------------------------
# Pitch / scale types
# -----------------------------

class PitchBasisData(str, Enum):
    NEUTRAL_UPPER = "neutral_upper"
    NEUTRAL_LOWER = "neutral_lower"
    NEUTRAL_CENTROID = "neutral_centroid"


class RelativePitchRefData(BaseModel):
    """
    Purely symbolic pitch.
    No absolute pitch or frequency is encoded in the score.
    """
    model_config = ConfigDict(extra="forbid")

    degree: int
    octave: int = 0
    alter: float = 0.0
    basis: PitchBasisData = PitchBasisData.NEUTRAL_UPPER


class RatioStepData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ratio_num: int = Field(gt=0)
    ratio_den: int = Field(gt=0)
    label: str | None = None


class EqualScaleData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["equal"]
    divisions: int = Field(gt=0)
    period_ratio: float = Field(default=2.0, gt=1.0)
    names: list[str] = Field(default_factory=list)


class RatioScaleData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["ratio"]
    steps: list[RatioStepData]
    period_ratio: float = Field(default=2.0, gt=1.0)
    names: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_steps(self) -> "RatioScaleData":
        if not self.steps:
            raise ValueError("ratio scale must not be empty")
        return self


ScaleData = EqualScaleData | RatioScaleData


class NeutralReferenceData(BaseModel):
    """
    Conceptual anchor for symbolic pitch interpretation.
    Still does not specify any absolute pitch.
    """
    model_config = ConfigDict(extra="forbid")

    basis: PitchBasisData = PitchBasisData.NEUTRAL_UPPER


# -----------------------------
# Ornamentation
# -----------------------------

class OrnamentKindData(str, Enum):
    VIBRATO = "vibrato"
    TRILL = "trill"
    MORDENT = "mordent"
    TURN = "turn"
    GLIDE = "glide"
    TREMOLO = "tremolo"


class OrnamentData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: OrnamentKindData
    start: float = Field(ge=0)
    end: float = Field(ge=0)

    depth: float | None = None
    rate_hz: float | None = Field(default=None, ge=0)
    aux_interval_steps: float | None = None
    shape: str | None = None

    @model_validator(mode="after")
    def validate_span(self) -> "OrnamentData":
        if self.end < self.start:
            raise ValueError("ornament end must be >= ornament start")
        return self


# -----------------------------
# Note / clack events
# -----------------------------

class NoteEventData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: float = Field(ge=0)
    duration: float = Field(gt=0)
    pitch: RelativePitchRefData
    ornaments: list[OrnamentData] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_ornaments(self) -> "NoteEventData":
        for orn in self.ornaments:
            if orn.end > self.duration:
                raise ValueError("ornament extends beyond note duration")
        return self


class ClackTypeData(str, Enum):
    HARD = "hard"
    SOFT = "soft"
    CLOSE = "close"


class ClackEventData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: float = Field(ge=0)
    clack_type: ClackTypeData


# -----------------------------
# Chunk / speaker / score
# -----------------------------

class ChunkData(CommonChunkData):
    """
    A stretch of speech between pauses.

    Each chunk contains:
    - an upper note line
    - a lower note line
    - clack events
    - chunk-level expression curves
    - subtitle annotations
    """
    upper_notes: list[NoteEventData]
    lower_notes: list[NoteEventData]
    clacks: list[ClackEventData] = Field(default_factory=list)
    expression: list[ExpressionCurveData] = Field(default_factory=list)

    @staticmethod
    def _check_event_order(name: str, events: list) -> None:
        starts = [e.start for e in events]
        if starts != sorted(starts):
            raise ValueError(f"{name} must be ordered by start time")

    @model_validator(mode="after")
    def validate_chunk(self) -> "ChunkData":
        self._check_event_order("upper_notes", self.upper_notes)
        self._check_event_order("lower_notes", self.lower_notes)
        self._check_event_order("clacks", self.clacks)

        for note in self.upper_notes:
            if note.start + note.duration > self.duration:
                raise ValueError("upper note extends beyond chunk duration")

        for note in self.lower_notes:
            if note.start + note.duration > self.duration:
                raise ValueError("lower note extends beyond chunk duration")

        for clack in self.clacks:
            if clack.start > self.duration:
                raise ValueError("clack extends beyond chunk duration")

        for ec in self.expression:
            if (
                ec.signal.is_piecewise
                and ec.signal.last_segment_start is not None
                and ec.signal.last_segment_start > self.duration
            ):
                raise ValueError(
                    f"expression signal '{ec.channel}' extends beyond chunk duration"
                )

        return self


class ScoreGlobalData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time_unit: Literal["s"] = "s"
    scale: ScaleData
    neutral_reference: NeutralReferenceData = Field(default_factory=NeutralReferenceData)


class FitherScoreV2Data(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    format: Literal["fither-score-v2"] = "fither-score-v2"
    global_: ScoreGlobalData = Field(validation_alias="global", serialization_alias="global")
    expression_context: ExpressionContextData = Field(default_factory=ExpressionContextData)
    speakers: SpeakerDefinitionsData
    chunks: list[ChunkData]

    @staticmethod
    def _validate_non_overlapping_speaker_chunks(chunks: list[ChunkData]) -> None:
        chunks_by_speaker: dict[str, list[ChunkData]] = {}
        for chunk in chunks:
            chunks_by_speaker.setdefault(chunk.speaker, []).append(chunk)

        for speaker, speaker_chunks in chunks_by_speaker.items():
            ordered = sorted(speaker_chunks, key=lambda chunk: chunk.start)
            for previous, current in zip(ordered, ordered[1:]):
                if current.start < previous.start + previous.duration:
                    raise ValueError(
                        f"chunks '{previous.id}' and '{current.id}' overlap for speaker '{speaker}'"
                    )

    @model_validator(mode="after")
    def validate_refs(self) -> "FitherScoreV2Data":
        defined_speakers = inline_speakers(self.speakers)
        if defined_speakers is not None:
            for key, speaker in defined_speakers.items():
                if key != speaker.id:
                    raise ValueError(f"speaker key '{key}' must match speaker.id")

        starts = [c.start for c in self.chunks]
        if starts != sorted(starts):
            raise ValueError("chunks must be ordered by start")

        self._validate_non_overlapping_speaker_chunks(self.chunks)

        if defined_speakers is not None:
            valid_speakers = set(defined_speakers.keys())
            for chunk in self.chunks:
                if chunk.speaker not in valid_speakers:
                    raise ValueError(
                        f"unknown speaker '{chunk.speaker}' in chunk '{chunk.id}'"
                    )

        return self

    def to_json(self, *, indent: int | None = None) -> str:
        return self.model_dump_json(indent=indent, by_alias=True)
