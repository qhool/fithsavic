from __future__ import annotations

import re
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.common import ExpressionContext, Signal
from src.schemas.speaker import Speaker, SpeakerDefinitions, inline_speakers


class ExpressionChannel(str, Enum):
    VOLUME = "volume"
    BRIGHTNESS = "brightness"
    NOISINESS = "noisiness"
    ROUGHNESS = "roughness"
    COLOR = "color"


class ExpressionCurve(BaseModel):
    model_config = ConfigDict(extra="forbid")

    channel: ExpressionChannel
    signal: Signal


# -----------------------------
# Pitch / scale types
# -----------------------------

class PitchBasis(str, Enum):
    NEUTRAL_UPPER = "neutral_upper"
    NEUTRAL_LOWER = "neutral_lower"
    NEUTRAL_CENTROID = "neutral_centroid"


class RelativePitchRef(BaseModel):
    """
    Purely symbolic pitch.
    No absolute pitch or frequency is encoded in the score.
    """
    model_config = ConfigDict(extra="forbid")

    degree: int
    octave: int = 0
    alter: float = 0.0
    basis: PitchBasis = PitchBasis.NEUTRAL_UPPER


class RatioStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ratio_num: int = Field(gt=0)
    ratio_den: int = Field(gt=0)
    label: str | None = None


class EqualScale(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["equal"]
    divisions: int = Field(gt=0)
    period_ratio: float = Field(default=2.0, gt=1.0)
    names: list[str] = Field(default_factory=list)


class RatioScale(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["ratio"]
    steps: list[RatioStep]
    period_ratio: float = Field(default=2.0, gt=1.0)
    names: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_steps(self) -> "RatioScale":
        if not self.steps:
            raise ValueError("ratio scale must not be empty")
        return self


Scale = EqualScale | RatioScale


class NeutralReference(BaseModel):
    """
    Conceptual anchor for symbolic pitch interpretation.
    Still does not specify any absolute pitch.
    """
    model_config = ConfigDict(extra="forbid")

    basis: PitchBasis = PitchBasis.NEUTRAL_UPPER


# -----------------------------
# Ornamentation
# -----------------------------

class OrnamentKind(str, Enum):
    VIBRATO = "vibrato"
    TRILL = "trill"
    MORDENT = "mordent"
    TURN = "turn"
    GLIDE = "glide"
    TREMOLO = "tremolo"


class Ornament(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: OrnamentKind
    start: float = Field(ge=0)
    end: float = Field(ge=0)

    depth: float | None = None
    rate_hz: float | None = Field(default=None, ge=0)
    aux_interval_steps: float | None = None
    shape: str | None = None

    @model_validator(mode="after")
    def validate_span(self) -> "Ornament":
        if self.end < self.start:
            raise ValueError("ornament end must be >= ornament start")
        return self


# -----------------------------
# Note / clack events
# -----------------------------

class NoteEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: float = Field(ge=0)
    duration: float = Field(gt=0)
    pitch: RelativePitchRef
    ornaments: list[Ornament] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_ornaments(self) -> "NoteEvent":
        for orn in self.ornaments:
            if orn.end > self.duration:
                raise ValueError("ornament extends beyond note duration")
        return self


class ClackType(str, Enum):
    HARD = "hard"
    SOFT = "soft"
    CLOSE = "close"


class ClackEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: float = Field(ge=0)
    clack_type: ClackType


# -----------------------------
# Subtitle types
# -----------------------------

class TokenizationMethod(str, Enum):
    EXPLICIT = "explicit"
    WORDS = "words"


class TokenSpan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: int = Field(ge=0)
    end: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_span(self) -> "TokenSpan":
        if self.end < self.start:
            raise ValueError("token span end must be >= start")
        return self


class ExplicitTokenizedLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    token_spans: list[TokenSpan]
    time_indices: list[float]

    @model_validator(mode="after")
    def validate_line(self) -> "ExplicitTokenizedLine":
        if not self.text:
            raise ValueError("text must not be empty")
        if not self.token_spans:
            raise ValueError("explicit-tokenized line must contain at least one token span")
        if len(self.time_indices) != len(self.token_spans):
            raise ValueError("time_indices length must equal token_spans length")

        spans = [(s.start, s.end) for s in self.token_spans]
        if spans != sorted(spans):
            raise ValueError("token spans must be ordered")

        prev_end = -1
        for span in self.token_spans:
            if span.end > len(self.text):
                raise ValueError("token span exceeds text length")
            if span.start < prev_end:
                raise ValueError("token spans must not overlap")
            prev_end = span.end

        if self.time_indices != sorted(self.time_indices):
            raise ValueError("time_indices must be nondecreasing")
        if any(t < 0 for t in self.time_indices):
            raise ValueError("time indices must be >= 0")

        return self


class WordTokenizedLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    time_indices: list[float]

    @model_validator(mode="after")
    def validate_line(self) -> "WordTokenizedLine":
        if not self.text:
            raise ValueError("text must not be empty")

        tokens = re.findall(r"\w+", self.text)
        if not tokens:
            raise ValueError("word-tokenized line must contain at least one token")

        if len(self.time_indices) != len(tokens):
            raise ValueError("time_indices length must equal number of \\w+ tokens")

        if self.time_indices != sorted(self.time_indices):
            raise ValueError("time_indices must be nondecreasing")
        if any(t < 0 for t in self.time_indices):
            raise ValueError("time indices must be >= 0")

        return self


class ExplicitSubtitleGroup(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str | None = None
    tokenization: Literal["explicit"] = "explicit"
    lines: list[ExplicitTokenizedLine]

    @model_validator(mode="after")
    def validate_group(self) -> "ExplicitSubtitleGroup":
        if not self.lines:
            raise ValueError("subtitle group must contain at least one line")
        return self


class WordSubtitleGroup(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str | None = None
    tokenization: Literal["words"] = "words"
    lines: list[WordTokenizedLine]

    @model_validator(mode="after")
    def validate_group(self) -> "WordSubtitleGroup":
        if not self.lines:
            raise ValueError("subtitle group must contain at least one line")
        return self


SubtitleGroup = ExplicitSubtitleGroup | WordSubtitleGroup


class SubtitleBlock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: float = Field(ge=0)
    end: float = Field(ge=0)
    blocks: list[SubtitleGroup]

    @model_validator(mode="after")
    def validate_block(self) -> "SubtitleBlock":
        if self.end < self.start:
            raise ValueError("subtitle block end must be >= start")
        if not self.blocks:
            raise ValueError("subtitle block must contain at least one subtitle group")
        return self


# -----------------------------
# Chunk / speaker / score
# -----------------------------

class Chunk(BaseModel):
    """
    A stretch of speech between pauses.

    Each chunk contains:
    - an upper note line
    - a lower note line
    - clack events
    - chunk-level expression curves
    - subtitle annotations
    """
    model_config = ConfigDict(extra="forbid")

    id: str
    speaker: str
    start: float = Field(ge=0)
    duration: float = Field(gt=0)

    upper_notes: list[NoteEvent]
    lower_notes: list[NoteEvent]
    clacks: list[ClackEvent] = Field(default_factory=list)
    expression: list[ExpressionCurve] = Field(default_factory=list)
    subtitles: list[SubtitleBlock] = Field(default_factory=list)

    @staticmethod
    def _check_event_order(name: str, events: list) -> None:
        starts = [e.start for e in events]
        if starts != sorted(starts):
            raise ValueError(f"{name} must be ordered by start time")

    @model_validator(mode="after")
    def validate_chunk(self) -> "Chunk":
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

        for subtitle in self.subtitles:
            if subtitle.start > self.duration or subtitle.end > self.duration:
                raise ValueError("subtitle block extends beyond chunk duration")

            for group in subtitle.blocks:
                for line in group.lines:
                    for t in line.time_indices:
                        if t < subtitle.start or t > subtitle.end:
                            raise ValueError(
                                "subtitle time index must lie within its subtitle block"
                            )

        return self


class ScoreGlobal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time_unit: Literal["s"] = "s"
    scale: Scale
    neutral_reference: NeutralReference = Field(default_factory=NeutralReference)


class FitherScoreV2(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    format: Literal["fither-score-v2"] = "fither-score-v2"
    global_: ScoreGlobal = Field(validation_alias="global", serialization_alias="global")
    expression_context: ExpressionContext = Field(default_factory=ExpressionContext)
    speakers: SpeakerDefinitions
    chunks: list[Chunk]

    @staticmethod
    def _validate_non_overlapping_speaker_chunks(chunks: list[Chunk]) -> None:
        chunks_by_speaker: dict[str, list[Chunk]] = {}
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
    def validate_refs(self) -> "FitherScoreV2":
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
