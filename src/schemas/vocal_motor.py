from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.schemas.common import CommonChunkData, ExpressionContextData, SignalData
from src.schemas.speaker import SpeakerDefinitionsData, inline_speakers


class RespirationData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    air_sac_pressure_drive: SignalData
    expiratory_drive: SignalData
    inspiratory_brake: SignalData


class SyrinxSideData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    labial_tension: SignalData
    medial_adduction: SignalData
    lateral_abduction: SignalData


class UpperTractData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    laryngeal_aperture: SignalData


class TongueData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protraction: SignalData
    retraction: SignalData
    elevation: SignalData
    depression: SignalData
    arching: SignalData
    tip_constriction: SignalData


class ClackEventData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    t: Annotated[float, Field(ge=0)]
    closure_drive: Annotated[float, Field(ge=0, le=1)]


class BreathSectionData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: Annotated[float, Field(ge=0)]
    duration: Annotated[float, Field(gt=0)]
    drive: Annotated[float, Field(ge=0, le=1)]
    nasal_fraction: Annotated[float, Field(ge=0, le=1)] = 0.35


class JawData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    position: SignalData
    clacks: list[ClackEventData]


class ChannelsData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    respiration: RespirationData
    syrinx_left: SyrinxSideData
    syrinx_right: SyrinxSideData
    upper_tract: UpperTractData
    tongue: TongueData
    jaw: JawData


class VocalMotorChunkData(CommonChunkData):
    channels: ChannelsData
    breaths: list[BreathSectionData] = Field(default_factory=list)

    @staticmethod
    def _check_signal_span(name: str, signal: SignalData, duration: float) -> None:
        if (
            signal.is_piecewise
            and signal.last_segment_start is not None
            and signal.last_segment_start > duration
        ):
            raise ValueError(f"channel signal '{name}' extends beyond chunk duration")

    @model_validator(mode="after")
    def validate_chunk(self) -> "VocalMotorChunkData":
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

        breath_starts = [breath.start for breath in self.breaths]
        if breath_starts != sorted(breath_starts):
            raise ValueError("breaths must be ordered by start")
        for breath in self.breaths:
            if breath.start + breath.duration > self.duration:
                raise ValueError("breath section extends beyond chunk duration")

        return self


class MetaData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    time_unit: str = "s"
    value_domain: str = "normalized"
    value_range: tuple[float, float] = (0.0, 1.0)

    @model_validator(mode="after")
    def validate_fixed_values(self) -> "MetaData":
        if self.time_unit != "s":
            raise ValueError("meta.time_unit must be 's'")
        if self.value_domain != "normalized":
            raise ValueError("meta.value_domain must be 'normalized'")
        if self.value_range != (0.0, 1.0):
            raise ValueError("meta.value_range must be [0.0, 1.0]")
        return self


class VocalMotorControlData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: str = "fither-vocal-motor-control-v1"
    meta: MetaData
    expression_context: ExpressionContextData = Field(default_factory=ExpressionContextData)
    speakers: SpeakerDefinitionsData | None = None
    chunks: list[VocalMotorChunkData]

    @staticmethod
    def _validate_non_overlapping_speaker_chunks(chunks: list[VocalMotorChunkData]) -> None:
        chunks_by_speaker: dict[str, list[VocalMotorChunkData]] = {}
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
    def validate_format(self) -> "VocalMotorControlData":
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
