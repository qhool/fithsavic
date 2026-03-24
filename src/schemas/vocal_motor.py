from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.common import ExpressionContext, Signal
from src.schemas.speaker import SpeakerDefinitions, inline_speakers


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


class VocalMotorChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    speaker: str
    start: Annotated[float, Field(ge=0)]
    duration: Annotated[float, Field(gt=0)]
    channels: Channels

    @staticmethod
    def _check_signal_span(name: str, signal: Signal, duration: float) -> None:
        if (
            signal.is_piecewise
            and signal.last_segment_start is not None
            and signal.last_segment_start > duration
        ):
            raise ValueError(f"channel signal '{name}' extends beyond chunk duration")

    @model_validator(mode="after")
    def validate_chunk(self) -> "VocalMotorChunk":
        signals = (
            ("respiration.air_sac_pressure_drive", self.channels.respiration.air_sac_pressure_drive),
            ("respiration.expiratory_drive", self.channels.respiration.expiratory_drive),
            ("respiration.inspiratory_brake", self.channels.respiration.inspiratory_brake),
            ("syrinx_left.labial_tension", self.channels.syrinx_left.labial_tension),
            ("syrinx_left.medial_adduction", self.channels.syrinx_left.medial_adduction),
            ("syrinx_left.lateral_abduction", self.channels.syrinx_left.lateral_abduction),
            ("syrinx_right.labial_tension", self.channels.syrinx_right.labial_tension),
            ("syrinx_right.medial_adduction", self.channels.syrinx_right.medial_adduction),
            ("syrinx_right.lateral_abduction", self.channels.syrinx_right.lateral_abduction),
            ("upper_tract.laryngeal_aperture", self.channels.upper_tract.laryngeal_aperture),
            ("tongue.protraction", self.channels.tongue.protraction),
            ("tongue.retraction", self.channels.tongue.retraction),
            ("tongue.elevation", self.channels.tongue.elevation),
            ("tongue.depression", self.channels.tongue.depression),
            ("tongue.arching", self.channels.tongue.arching),
            ("tongue.tip_constriction", self.channels.tongue.tip_constriction),
            ("jaw.position", self.channels.jaw.position),
        )
        for name, signal in signals:
            self._check_signal_span(name, signal, self.duration)

        clack_times = [clack.t for clack in self.channels.jaw.clacks]
        if clack_times != sorted(clack_times):
            raise ValueError("jaw.clacks must be ordered by time")

        for clack in self.channels.jaw.clacks:
            if clack.t > self.duration:
                raise ValueError("jaw clack extends beyond chunk duration")

        return self


class Meta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time_unit: str = "s"
    value_domain: str = "normalized"
    value_range: tuple[float, float] = (0.0, 1.0)

    @model_validator(mode="after")
    def validate_fixed_values(self) -> "Meta":
        if self.time_unit != "s":
            raise ValueError("meta.time_unit must be 's'")
        if self.value_domain != "normalized":
            raise ValueError("meta.value_domain must be 'normalized'")
        if self.value_range != (0.0, 1.0):
            raise ValueError("meta.value_range must be [0.0, 1.0]")
        return self


class VocalMotorControl(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: str = "fither-vocal-motor-control-v1"
    meta: Meta
    expression_context: ExpressionContext = Field(default_factory=ExpressionContext)
    speakers: SpeakerDefinitions | None = None
    chunks: list[VocalMotorChunk]

    @staticmethod
    def _validate_non_overlapping_speaker_chunks(chunks: list[VocalMotorChunk]) -> None:
        chunks_by_speaker: dict[str, list[VocalMotorChunk]] = {}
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
    def validate_format(self) -> "VocalMotorControl":
        if self.format != "fither-vocal-motor-control-v1":
            raise ValueError("format must be 'fither-vocal-motor-control-v1'")
        defined_speakers = inline_speakers(self.speakers)
        if defined_speakers is not None:
            for key, speaker in defined_speakers.items():
                if key != speaker.id:
                    raise ValueError(f"speaker key '{key}' must match speaker.id")

        starts = [chunk.start for chunk in self.chunks]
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
