from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
import time
from typing import Callable

import sympy as sp
from sympy.parsing.sympy_parser import parse_expr

from src.logging_utils import get_logger
from src.schemas.common import (
    ChunkMetadataData,
    ChunkProvenanceData,
    CommonChunkData,
    ExplicitSubtitleGroupData,
    ExplicitTokenizedLineData,
    ExpressionContextData,
    SignalData,
    SignalSegmentData,
    SubtitleBlockData,
    SYMPY_BUILTINS,
    SYMPY_GLOBALS,
    TIME_SYMBOL,
    TokenSpanData,
    WordSubtitleGroupData,
    WordTokenizedLineData,
)
from src.schemas.score import (
    ChunkData,
    ClackEventData as ScoreClackEventData,
    ClackTypeData,
    EqualScaleData,
    ExpressionChannel,
    ExpressionCurveData,
    FitherScoreV2Data,
    NeutralReferenceData,
    NoteEventData,
    OrnamentData,
    OrnamentKindData,
    PitchBasisData,
    RatioScaleData,
    RatioStepData,
    RelativePitchRefData,
    ScoreGlobalData,
)
from src.schemas.speaker import (
    AcousticProfileData,
    AmplifierOrganProfileData,
    BreathProfileData,
    CharacteristicTuneData,
    ClackClosureProfileData,
    ClackProfileData,
    ClackTimbreData,
    PitchMappingData,
    RelativePitchMappingData,
    SourceControlMappingData,
    SourceSideMappingData,
    SpeakerData,
    SpeakerDefinitionsData,
    SpeakerDefinitionsFileRefData,
    TuneAnchorPointData,
    WhistleTimbreData,
    inline_speakers,
)
from src.schemas.writing import ClusterSpecData, ClusterSpecDocumentData, OnsetSpecData, RadialSpecData
from src.schemas.vocal_motor import (
    BreathSectionData,
    ChannelsData,
    ClackEventData as VocalMotorClackEventData,
    JawData,
    MetaData,
    RespirationData,
    SyrinxSideData,
    TongueData,
    UpperTractData,
    VocalMotorChunkData,
    VocalMotorControlData,
)

TokenSpan = TokenSpanData
ExplicitTokenizedLine = ExplicitTokenizedLineData
WordTokenizedLine = WordTokenizedLineData
ExplicitSubtitleGroup = ExplicitSubtitleGroupData
WordSubtitleGroup = WordSubtitleGroupData
SubtitleBlock = SubtitleBlockData
ChunkMetadata = ChunkMetadataData
ChunkProvenance = ChunkProvenanceData

PitchBasis = PitchBasisData
RelativePitchRef = RelativePitchRefData
RatioStep = RatioStepData
EqualScale = EqualScaleData
RatioScale = RatioScaleData
NeutralReference = NeutralReferenceData
OrnamentKind = OrnamentKindData
Ornament = OrnamentData
NoteEvent = NoteEventData
ClackType = ClackTypeData
ClackEvent = ScoreClackEventData
ScoreGlobal = ScoreGlobalData

TuneAnchorPoint = TuneAnchorPointData
CharacteristicTune = CharacteristicTuneData
WhistleTimbre = WhistleTimbreData
ClackTimbre = ClackTimbreData
RelativePitchMapping = RelativePitchMappingData
PitchMapping = PitchMappingData
SourceSideMapping = SourceSideMappingData
SourceControlMapping = SourceControlMappingData
ClackClosureProfile = ClackClosureProfileData
ClackProfile = ClackProfileData
BreathProfile = BreathProfileData
AmplifierOrganProfile = AmplifierOrganProfileData
AcousticProfile = AcousticProfileData
SpeakerFileRef = SpeakerDefinitionsFileRefData

BreathSection = BreathSectionData
VocalMotorClackEvent = VocalMotorClackEventData
Meta = MetaData


logger = get_logger(__name__)


class WidthClass(IntEnum):
    UNISON = 0
    MINOR_THIRD = 1
    PERFECT_FOURTH = 2
    PERFECT_FIFTH = 3
    OCTAVE = 4


_WIDTH_CLASS_SEMITONES = {
    WidthClass.UNISON: 0,
    WidthClass.MINOR_THIRD: 3,
    WidthClass.PERFECT_FOURTH: 5,
    WidthClass.PERFECT_FIFTH: 7,
    WidthClass.OCTAVE: 12,
}

_WIDTH_CLASS_RATIOS = {
    WidthClass.UNISON: (1, 1),
    WidthClass.MINOR_THIRD: (6, 5),
    WidthClass.PERFECT_FOURTH: (4, 3),
    WidthClass.PERFECT_FIFTH: (3, 2),
    WidthClass.OCTAVE: (2, 1),
}


def width_class_semitones(width: WidthClass | int) -> int:
    cls = WidthClass(int(width))
    return _WIDTH_CLASS_SEMITONES[cls]


def width_class_ratio(width: WidthClass | int) -> tuple[int, int]:
    cls = WidthClass(int(width))
    return _WIDTH_CLASS_RATIOS[cls]


@dataclass(frozen=True)
class RadialSpec:
    onset_type: str = "none"
    curvature: str = "straight"
    separation_indicator: int = 0

    @classmethod
    def from_schema(cls, radial: RadialSpecData) -> "RadialSpec":
        onset = radial.onset.onsetType if isinstance(radial.onset, OnsetSpecData) else radial.onset
        separation_indicator = radial.separationIndicator
        if separation_indicator is None and radial.lengthClass is not None:
            separation_indicator = radial.lengthClass - 1
        if separation_indicator is None:
            raise ValueError("radial spec must define separationIndicator or lengthClass")
        return cls(
            onset_type=onset,
            curvature=radial.curvature,
            separation_indicator=separation_indicator,
        )

    def to_logical_radial(self) -> dict[str, object]:
        return {
            "type": "radial",
            "onset": {"type": "onset", "onsetType": self.onset_type},
            "curvature": self.curvature,
            "separationIndicator": self.separation_indicator,
        }


@dataclass(frozen=True)
class ClusterSpec:
    id: str
    radials: list[RadialSpec]

    @classmethod
    def from_schema(cls, cluster: ClusterSpecData) -> "ClusterSpec":
        return cls(
            id=cluster.id,
            radials=[RadialSpec.from_schema(radial) for radial in cluster.radials],
        )

    def to_logical_cluster(self) -> dict[str, object]:
        return {
            "type": "cluster",
            "id": self.id,
            "anchor": {"type": "anchor", "shape": "dot"},
            "radials": [radial.to_logical_radial() for radial in self.radials],
        }


def cluster_specs_from_schema(document: ClusterSpecDocumentData) -> list[ClusterSpec]:
    return [ClusterSpec.from_schema(cluster) for cluster in document.root]


def cluster_specs_from_data(data: object) -> list[ClusterSpec]:
    if isinstance(data, dict) and "clusters" in data:
        cluster_defs = []
        for index, cluster in enumerate(data["clusters"]):
            cluster_payload = dict(cluster)
            cluster_payload.setdefault("id", f"cluster_{index + 1}")
            cluster_defs.append(cluster_payload)
        return cluster_specs_from_schema(ClusterSpecDocumentData.model_validate(cluster_defs))

    if isinstance(data, list):
        cluster_defs = []
        for index, cluster in enumerate(data):
            cluster_payload = dict(cluster)
            cluster_payload.setdefault("id", f"cluster_{index + 1}")
            cluster_defs.append(cluster_payload)
        return cluster_specs_from_schema(ClusterSpecDocumentData.model_validate(cluster_defs))

    raise ValueError("JSON DSL must be an object with 'clusters' or a list")


def _resolve_import_path(path: str, *, base_dir: str | Path | None = None) -> Path:
    resolved = Path(path)
    if resolved.is_absolute() or base_dir is None:
        return resolved

    base_path = Path(base_dir)
    candidates = [base_path / resolved]
    candidates.extend(parent / resolved for parent in base_path.parents)
    candidates.append(resolved)

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return candidates[0]


def load_speaker_definitions_file(
    path: str | Path,
    *,
    base_dir: str | Path | None = None,
) -> dict[str, SpeakerData]:
    resolved_path = _resolve_import_path(str(path), base_dir=base_dir)
    payload = json.loads(resolved_path.read_text(encoding="utf-8"))

    if not isinstance(payload, dict):
        raise ValueError(f"speaker definitions file '{resolved_path}' must contain a JSON object")

    if "id" in payload:
        speaker = SpeakerData.model_validate(payload)
        return {speaker.id: speaker}

    speakers: dict[str, SpeakerData] = {}
    for speaker_id, speaker_payload in payload.items():
        if not isinstance(speaker_payload, dict):
            raise ValueError(
                f"speaker definitions file '{resolved_path}' must map speaker ids to objects"
            )
        normalized_payload = dict(speaker_payload)
        normalized_payload.setdefault("id", speaker_id)
        speaker = SpeakerData.model_validate(normalized_payload)
        speakers[speaker_id] = speaker
    return speakers


def resolve_speaker_definitions(
    definitions: SpeakerDefinitionsData | None,
    *,
    base_dir: str | Path | None = None,
) -> dict[str, SpeakerData] | None:
    inline = inline_speakers(definitions)
    if inline is not None:
        return {speaker_id: speaker.model_copy(deep=True) for speaker_id, speaker in inline.items()}
    if definitions is None:
        return None
    return load_speaker_definitions_file(definitions.path, base_dir=base_dir)


def _parse_raw_expression(expr: str) -> sp.Expr:
    return parse_expr(
        expr,
        local_dict={**SYMPY_BUILTINS, "t": TIME_SYMBOL},
        global_dict=SYMPY_GLOBALS,
    )


def _expr_equal(left: sp.Expr, right: sp.Expr) -> bool:
    try:
        return bool(sp.simplify(left - right) == 0)
    except Exception:
        return sp.sstr(left) == sp.sstr(right)


def _expr_to_piece(expr: sp.Expr) -> float | str:
    simplified = sp.simplify(expr)
    if simplified.free_symbols:
        return sp.sstr(simplified)
    if simplified.is_number:
        return float(simplified)
    return sp.sstr(simplified)


@dataclass
class Signal:
    expr: sp.Expr | None = None
    segments: list[tuple[float, sp.Expr]] | None = None

    @classmethod
    def constant(cls, value: float | int) -> "Signal":
        return cls(expr=sp.Float(float(value)))

    @classmethod
    def reference(cls, name: str) -> "Signal":
        return cls(expr=sp.Symbol(name, real=True))

    @classmethod
    def from_expr(cls, expr: sp.Expr | float | int) -> "Signal":
        if isinstance(expr, (float, int)) and not isinstance(expr, bool):
            return cls.constant(float(expr))
        return cls(expr=sp.sympify(expr))

    @classmethod
    def from_schema(
        cls,
        signal: SignalData,
        *,
        context: ExpressionContextData | None = None,
    ) -> "Signal":
        context = context or ExpressionContextData()
        if not signal.is_piecewise:
            if isinstance(signal.root, str):
                return cls(expr=context.parse_expression(signal.root))
            return cls.constant(float(signal.root))

        segments: list[tuple[float, sp.Expr]] = []
        for segment in signal.segments:
            if isinstance(segment.value, str):
                expr = context.parse_expression(segment.value)
            else:
                expr = sp.Float(float(segment.value))
            segments.append((segment.start, expr))
        return cls(segments=segments)

    @classmethod
    def piecewise_constant(
        cls,
        segments: list[tuple[float, float | int | sp.Expr]],
    ) -> "Signal":
        return cls(
            segments=[
                (start, sp.Float(float(value)) if isinstance(value, (float, int)) and not isinstance(value, bool) else sp.sympify(value))
                for start, value in segments
            ]
        )

    def copy(self) -> "Signal":
        return Signal(
            expr=self.expr,
            segments=None if self.segments is None else list(self.segments),
        )

    @property
    def is_piecewise(self) -> bool:
        return self.segments is not None

    def _expr_at(self, t: float) -> sp.Expr:
        if self.segments is None:
            if self.expr is None:
                raise ValueError("symbolic signal has no expression")
            return self.expr

        active = self.segments[0][1]
        for start, expr in self.segments:
            if start <= t:
                active = expr
            else:
                break
        return active

    def _segment_boundaries(self) -> list[float]:
        if self.segments is None:
            return [0.0]
        return [start for start, _ in self.segments]

    def _combine(
        self,
        other: "Signal | float | int | sp.Expr",
        op: Callable[[sp.Expr, sp.Expr], sp.Expr],
    ) -> "Signal":
        other_signal = other if isinstance(other, Signal) else Signal.from_expr(other)

        if self.segments is None and other_signal.segments is None:
            return Signal(expr=sp.simplify(op(self.expr, other_signal.expr)))

        boundaries = sorted(set(self._segment_boundaries() + other_signal._segment_boundaries()))
        combined: list[tuple[float, sp.Expr]] = []
        for boundary in boundaries:
            expr = sp.simplify(op(self._expr_at(boundary), other_signal._expr_at(boundary)))
            if combined and _expr_equal(combined[-1][1], expr):
                continue
            combined.append((boundary, expr))
        return Signal(segments=combined)

    def apply(self, fn: Callable[[sp.Expr], sp.Expr]) -> "Signal":
        if self.segments is None:
            return Signal(expr=sp.simplify(fn(self.expr)))
        return Signal(
            segments=[(start, sp.simplify(fn(expr))) for start, expr in self.segments]
        )

    def clamp(self, minimum: float = 0.0, maximum: float = 1.0) -> "Signal":
        lower = sp.Float(float(minimum))
        upper = sp.Float(float(maximum))
        return self.apply(lambda expr: sp.Min(upper, sp.Max(lower, expr)))

    def to_sympy(
        self,
        _context: ExpressionContext | ExpressionContextData | None = None,
        *,
        end: float | None = None,
    ) -> sp.Expr:
        if _context is None:
            if self.segments is None:
                if self.expr is None:
                    raise ValueError("symbolic signal has no expression")
                return self.expr

            branches: list[tuple[sp.Expr, sp.Expr | bool]] = []
            for index, (start, expr) in enumerate(self.segments):
                next_start = self.segments[index + 1][0] if index + 1 < len(self.segments) else None
                lower_bound = TIME_SYMBOL >= sp.Float(float(start))
                if next_start is not None:
                    condition = sp.And(lower_bound, TIME_SYMBOL < sp.Float(float(next_start)))
                elif end is not None:
                    condition = sp.And(lower_bound, TIME_SYMBOL < sp.Float(float(end)))
                else:
                    condition = lower_bound
                branches.append((expr, condition))
            branches.append((sp.nan, True))
            return sp.piecewise_fold(sp.Piecewise(*branches))

        context_schema = _context.to_schema() if isinstance(_context, ExpressionContext) else _context
        return self.to_schema().to_sympy(context_schema, end=end)

    def compile_evaluator(
        self,
        _context: ExpressionContext | ExpressionContextData | None = None,
        *,
        end: float | None = None,
    ) -> Callable[[float], float]:
        context_schema = _context.to_schema() if isinstance(_context, ExpressionContext) else _context
        compile_started_at = time.monotonic()

        if self.segments is not None:
            starts = [float(start) for start, _ in self.segments]
            compiled_segments = [
                self._compile_scalar_expr(expr, context_schema=context_schema, end=end)
                for _, expr in self.segments
            ]
            logger.debug(
                "Compiled piecewise evaluator in %.3fs segments=%d",
                time.monotonic() - compile_started_at,
                len(compiled_segments),
            )

            def evaluate_piecewise(t: float) -> float:
                local_t = float(t)
                index = bisect_right(starts, local_t) - 1
                if index < 0:
                    index = 0
                if index >= len(compiled_segments):
                    index = len(compiled_segments) - 1
                return compiled_segments[index](local_t)

            return evaluate_piecewise

        compiled_scalar = self._compile_scalar_expr(
            self.expr,
            context_schema=context_schema,
            end=end,
        )
        logger.debug(
            "Compiled scalar evaluator in %.3fs expr=%s",
            time.monotonic() - compile_started_at,
            sp.sstr(self.expr) if self.expr is not None else "<none>",
        )
        return compiled_scalar

    def _compile_scalar_expr(
        self,
        expr: sp.Expr | None,
        *,
        context_schema: ExpressionContextData | None,
        end: float | None,
    ) -> Callable[[float], float]:
        if expr is None:
            raise ValueError("symbolic signal has no expression")

        free_symbols = set(expr.free_symbols)
        unresolved = {symbol.name for symbol in free_symbols if symbol != TIME_SYMBOL}
        if unresolved:
            if context_schema is None:
                raise ValueError(
                    f"cannot compile expression with unresolved symbols without context: {sorted(unresolved)}"
                )
            expr = self.to_sympy(context_schema, end=end)

        simplified = sp.simplify(expr)
        if not simplified.free_symbols:
            value = float(sp.N(simplified))
            return lambda t, constant=value: constant

        expr_text = sp.sstr(simplified)
        logger.debug("Compiling SymPy evaluator expression=%s", expr_text)
        compiled = sp.lambdify(
            TIME_SYMBOL,
            simplified,
            modules=[
                {"Min": min, "Max": max, "Abs": abs},
                "math",
                "sympy",
            ],
        )

        def evaluate_compiled(t: float) -> float:
            realized = compiled(float(t))
            return float(realized)

        return evaluate_compiled

    def evaluate(self, _context: ExpressionContext | ExpressionContextData | None = None, *, t: float) -> float:
        if _context is not None:
            expr = self.to_sympy(_context)
        else:
            expr = self._expr_at(t)
        realized = sp.N(expr.subs(TIME_SYMBOL, sp.Float(float(t))))
        return float(realized)

    def to_schema(self) -> SignalData:
        if self.segments is None:
            return SignalData.model_validate(_expr_to_piece(self.expr))
        return SignalData.model_validate(
            [
                SignalSegmentData(start=start, value=_expr_to_piece(expr))
                for start, expr in self.segments
            ]
        )

    def __add__(self, other: "Signal | float | int | sp.Expr") -> "Signal":
        return self._combine(other, lambda left, right: left + right)

    def __radd__(self, other: "Signal | float | int | sp.Expr") -> "Signal":
        return self.__add__(other)

    def __sub__(self, other: "Signal | float | int | sp.Expr") -> "Signal":
        return self._combine(other, lambda left, right: left - right)

    def __rsub__(self, other: "Signal | float | int | sp.Expr") -> "Signal":
        return Signal.from_expr(other)._combine(self, lambda left, right: left - right)

    def __mul__(self, other: "Signal | float | int | sp.Expr") -> "Signal":
        return self._combine(other, lambda left, right: left * right)

    def __rmul__(self, other: "Signal | float | int | sp.Expr") -> "Signal":
        return self.__mul__(other)

    def __truediv__(self, other: "Signal | float | int | sp.Expr") -> "Signal":
        return self._combine(other, lambda left, right: left / right)

    def __neg__(self) -> "Signal":
        return self.apply(lambda expr: -expr)


@dataclass
class ExpressionContext:
    schema: ExpressionContextData = field(default_factory=ExpressionContextData)
    signals: dict[str, Signal] = field(default_factory=dict)

    @classmethod
    def from_schema(cls, schema: ExpressionContextData) -> "ExpressionContext":
        context = cls(schema=schema.model_copy(deep=True))
        for name, signal in schema.signals.items():
            context.signals[name] = Signal.from_schema(signal, context=schema)
        return context

    def add_signal(self, name: str, signal: Signal) -> Signal:
        self.signals[name] = signal
        return Signal.reference(name)

    def parse_expression(self, expr: str) -> sp.Expr:
        return self.schema.parse_expression(expr)

    def to_schema(self) -> ExpressionContextData:
        schema = self.schema.model_copy(deep=True)
        schema.signals = {
            name: signal.to_schema()
            for name, signal in self.signals.items()
        }
        return schema


@dataclass
class Speaker:
    schema: SpeakerData

    @classmethod
    def from_schema(cls, speaker: SpeakerData) -> "Speaker":
        return cls(schema=speaker.model_copy(deep=True))

    @classmethod
    def create(cls, **kwargs) -> "Speaker":
        return cls.from_schema(SpeakerData(**kwargs))

    def to_schema(self) -> SpeakerData:
        return self.schema.model_copy(deep=True)

    @property
    def id(self) -> str:
        return self.schema.id

    @id.setter
    def id(self, value: str) -> None:
        self.schema.id = value

    @property
    def name(self) -> str | None:
        return self.schema.name

    @name.setter
    def name(self, value: str | None) -> None:
        self.schema.name = value

    @property
    def channel(self) -> int | None:
        return self.schema.channel

    @channel.setter
    def channel(self, value: int | None) -> None:
        self.schema.channel = value

    @property
    def instrument(self) -> str | None:
        return self.schema.instrument

    @instrument.setter
    def instrument(self, value: str | None) -> None:
        self.schema.instrument = value

    @property
    def base_register_midi(self) -> int | None:
        return self.schema.base_register_midi

    @base_register_midi.setter
    def base_register_midi(self, value: int | None) -> None:
        self.schema.base_register_midi = value

    @property
    def characteristic_tune(self) -> CharacteristicTune | None:
        return self.schema.characteristic_tune

    @characteristic_tune.setter
    def characteristic_tune(self, value: CharacteristicTune | None) -> None:
        self.schema.characteristic_tune = value

    @property
    def whistle_timbre(self) -> WhistleTimbre | None:
        return self.schema.whistle_timbre

    @whistle_timbre.setter
    def whistle_timbre(self, value: WhistleTimbre | None) -> None:
        self.schema.whistle_timbre = value

    @property
    def clack_timbre(self) -> ClackTimbre | None:
        return self.schema.clack_timbre

    @clack_timbre.setter
    def clack_timbre(self, value: ClackTimbre | None) -> None:
        self.schema.clack_timbre = value

    @property
    def pitch_mapping(self) -> PitchMapping | None:
        return self.schema.pitch_mapping

    @pitch_mapping.setter
    def pitch_mapping(self, value: PitchMapping | None) -> None:
        self.schema.pitch_mapping = value

    @property
    def source_control_mapping(self) -> SourceControlMapping | None:
        return self.schema.source_control_mapping

    @source_control_mapping.setter
    def source_control_mapping(self, value: SourceControlMapping | None) -> None:
        self.schema.source_control_mapping = value

    @property
    def clack_profile(self) -> ClackProfile | None:
        return self.schema.clack_profile

    @clack_profile.setter
    def clack_profile(self, value: ClackProfile | None) -> None:
        self.schema.clack_profile = value

    @property
    def breath_profile(self) -> BreathProfile | None:
        return self.schema.breath_profile

    @breath_profile.setter
    def breath_profile(self, value: BreathProfile | None) -> None:
        self.schema.breath_profile = value

    @property
    def acoustic_profile(self) -> AcousticProfile | None:
        return self.schema.acoustic_profile

    @acoustic_profile.setter
    def acoustic_profile(self, value: AcousticProfile | None) -> None:
        self.schema.acoustic_profile = value


@dataclass
class ExpressionCurve:
    channel: str
    signal: Signal

    @classmethod
    def from_schema(
        cls,
        curve: ExpressionCurveData,
        *,
        context: ExpressionContextData,
    ) -> "ExpressionCurve":
        return cls(channel=curve.channel.value, signal=Signal.from_schema(curve.signal, context=context))

    def to_schema(self) -> ExpressionCurveData:
        return ExpressionCurveData(channel=self.channel, signal=self.signal.to_schema())


@dataclass
class ScoreChunk:
    id: str
    speaker: str
    start: float
    duration: float
    metadata: ChunkMetadataData
    subtitles: list[SubtitleBlockData]
    provenance: ChunkProvenanceData | None
    upper_notes: list[NoteEventData]
    lower_notes: list[NoteEventData]
    clacks: list[ScoreClackEventData]
    expression: list[ExpressionCurve]

    @classmethod
    def from_schema(
        cls,
        chunk: ChunkData,
        *,
        context: ExpressionContextData,
    ) -> "ScoreChunk":
        return cls(
            id=chunk.id,
            speaker=chunk.speaker,
            start=chunk.start,
            duration=chunk.duration,
            metadata=chunk.metadata.model_copy(deep=True),
            subtitles=[subtitle.model_copy(deep=True) for subtitle in chunk.subtitles],
            provenance=chunk.provenance.model_copy(deep=True) if chunk.provenance is not None else None,
            upper_notes=[note.model_copy(deep=True) for note in chunk.upper_notes],
            lower_notes=[note.model_copy(deep=True) for note in chunk.lower_notes],
            clacks=[clack.model_copy(deep=True) for clack in chunk.clacks],
            expression=[ExpressionCurve.from_schema(curve, context=context) for curve in chunk.expression],
        )

    def to_schema(self) -> ChunkData:
        return ChunkData(
            id=self.id,
            speaker=self.speaker,
            start=self.start,
            duration=self.duration,
            metadata=self.metadata.model_copy(deep=True),
            subtitles=[subtitle.model_copy(deep=True) for subtitle in self.subtitles],
            provenance=self.provenance.model_copy(deep=True) if self.provenance is not None else None,
            upper_notes=[note.model_copy(deep=True) for note in self.upper_notes],
            lower_notes=[note.model_copy(deep=True) for note in self.lower_notes],
            clacks=[clack.model_copy(deep=True) for clack in self.clacks],
            expression=[curve.to_schema() for curve in self.expression],
        )


@dataclass
class Score:
    global_: ScoreGlobalData
    expression_context: ExpressionContext
    speakers: dict[str, Speaker] | SpeakerDefinitionsFileRefData
    chunks: list[ScoreChunk]

    @property
    def format(self) -> str:
        return "fither-score-v2"

    @classmethod
    def from_schema(
        cls,
        score: FitherScoreV2Data,
        *,
        base_dir: str | Path | None = None,
        resolve_speakers_ref: bool = False,
    ) -> "Score":
        expression_context = ExpressionContext.from_schema(score.expression_context)
        resolved = (
            resolve_speaker_definitions(score.speakers, base_dir=base_dir)
            if resolve_speakers_ref
            else inline_speakers(score.speakers)
        )
        speakers = (
            {speaker_id: Speaker.from_schema(speaker) for speaker_id, speaker in resolved.items()}
            if resolved is not None
            else score.speakers.model_copy(deep=True)
        )
        return cls(
            global_=score.global_.model_copy(deep=True),
            expression_context=expression_context,
            speakers=speakers,
            chunks=[ScoreChunk.from_schema(chunk, context=score.expression_context) for chunk in score.chunks],
        )

    def to_schema(self) -> FitherScoreV2Data:
        speaker_defs: SpeakerDefinitionsData
        if isinstance(self.speakers, SpeakerDefinitionsFileRefData):
            speaker_defs = self.speakers.model_copy(deep=True)
        else:
            speaker_defs = {speaker_id: speaker.to_schema() for speaker_id, speaker in self.speakers.items()}
        return FitherScoreV2Data(
            global_=self.global_.model_copy(deep=True),
            expression_context=self.expression_context.to_schema(),
            speakers=speaker_defs,
            chunks=[chunk.to_schema() for chunk in self.chunks],
        )

    def to_json(self, *, indent: int | None = None) -> str:
        return self.to_schema().to_json(indent=indent)


@dataclass
class Respiration:
    air_sac_pressure_drive: Signal
    expiratory_drive: Signal
    inspiratory_brake: Signal

    @classmethod
    def from_schema(
        cls,
        respiration: RespirationData,
        *,
        context: ExpressionContextData,
    ) -> "Respiration":
        return cls(
            air_sac_pressure_drive=Signal.from_schema(
                respiration.air_sac_pressure_drive,
                context=context,
            ),
            expiratory_drive=Signal.from_schema(respiration.expiratory_drive, context=context),
            inspiratory_brake=Signal.from_schema(respiration.inspiratory_brake, context=context),
        )

    def to_schema(self) -> RespirationData:
        return RespirationData(
            air_sac_pressure_drive=self.air_sac_pressure_drive.to_schema(),
            expiratory_drive=self.expiratory_drive.to_schema(),
            inspiratory_brake=self.inspiratory_brake.to_schema(),
        )


@dataclass
class SyrinxSide:
    labial_tension: Signal
    medial_adduction: Signal
    lateral_abduction: Signal

    @classmethod
    def from_schema(
        cls,
        side: SyrinxSideData,
        *,
        context: ExpressionContextData,
    ) -> "SyrinxSide":
        return cls(
            labial_tension=Signal.from_schema(side.labial_tension, context=context),
            medial_adduction=Signal.from_schema(side.medial_adduction, context=context),
            lateral_abduction=Signal.from_schema(side.lateral_abduction, context=context),
        )

    def to_schema(self) -> SyrinxSideData:
        return SyrinxSideData(
            labial_tension=self.labial_tension.to_schema(),
            medial_adduction=self.medial_adduction.to_schema(),
            lateral_abduction=self.lateral_abduction.to_schema(),
        )


@dataclass
class UpperTract:
    laryngeal_aperture: Signal

    @classmethod
    def from_schema(
        cls,
        tract: UpperTractData,
        *,
        context: ExpressionContextData,
    ) -> "UpperTract":
        return cls(
            laryngeal_aperture=Signal.from_schema(tract.laryngeal_aperture, context=context)
        )

    def to_schema(self) -> UpperTractData:
        return UpperTractData(laryngeal_aperture=self.laryngeal_aperture.to_schema())


@dataclass
class Tongue:
    protraction: Signal
    retraction: Signal
    elevation: Signal
    depression: Signal
    arching: Signal
    tip_constriction: Signal

    @classmethod
    def from_schema(
        cls,
        tongue: TongueData,
        *,
        context: ExpressionContextData,
    ) -> "Tongue":
        return cls(
            protraction=Signal.from_schema(tongue.protraction, context=context),
            retraction=Signal.from_schema(tongue.retraction, context=context),
            elevation=Signal.from_schema(tongue.elevation, context=context),
            depression=Signal.from_schema(tongue.depression, context=context),
            arching=Signal.from_schema(tongue.arching, context=context),
            tip_constriction=Signal.from_schema(tongue.tip_constriction, context=context),
        )

    def to_schema(self) -> TongueData:
        return TongueData(
            protraction=self.protraction.to_schema(),
            retraction=self.retraction.to_schema(),
            elevation=self.elevation.to_schema(),
            depression=self.depression.to_schema(),
            arching=self.arching.to_schema(),
            tip_constriction=self.tip_constriction.to_schema(),
        )


@dataclass
class Jaw:
    position: Signal
    clacks: list[VocalMotorClackEventData]

    @classmethod
    def from_schema(
        cls,
        jaw: JawData,
        *,
        context: ExpressionContextData,
    ) -> "Jaw":
        return cls(
            position=Signal.from_schema(jaw.position, context=context),
            clacks=[clack.model_copy(deep=True) for clack in jaw.clacks],
        )

    def to_schema(self) -> JawData:
        return JawData(
            position=self.position.to_schema(),
            clacks=[clack.model_copy(deep=True) for clack in self.clacks],
        )


@dataclass
class Channels:
    respiration: Respiration
    syrinx_left: SyrinxSide
    syrinx_right: SyrinxSide
    upper_tract: UpperTract
    tongue: Tongue
    jaw: Jaw

    @classmethod
    def from_schema(
        cls,
        channels: ChannelsData,
        *,
        context: ExpressionContextData,
    ) -> "Channels":
        return cls(
            respiration=Respiration.from_schema(channels.respiration, context=context),
            syrinx_left=SyrinxSide.from_schema(channels.syrinx_left, context=context),
            syrinx_right=SyrinxSide.from_schema(channels.syrinx_right, context=context),
            upper_tract=UpperTract.from_schema(channels.upper_tract, context=context),
            tongue=Tongue.from_schema(channels.tongue, context=context),
            jaw=Jaw.from_schema(channels.jaw, context=context),
        )

    def to_schema(self) -> ChannelsData:
        return ChannelsData(
            respiration=self.respiration.to_schema(),
            syrinx_left=self.syrinx_left.to_schema(),
            syrinx_right=self.syrinx_right.to_schema(),
            upper_tract=self.upper_tract.to_schema(),
            tongue=self.tongue.to_schema(),
            jaw=self.jaw.to_schema(),
        )


@dataclass
class VocalMotorChunk:
    id: str
    speaker: str
    start: float
    duration: float
    metadata: ChunkMetadataData
    subtitles: list[SubtitleBlockData]
    provenance: ChunkProvenanceData | None
    channels: Channels
    breaths: list[BreathSectionData] = field(default_factory=list)

    @classmethod
    def from_schema(
        cls,
        chunk: VocalMotorChunkData,
        *,
        context: ExpressionContextData,
    ) -> "VocalMotorChunk":
        return cls(
            id=chunk.id,
            speaker=chunk.speaker,
            start=chunk.start,
            duration=chunk.duration,
            metadata=chunk.metadata.model_copy(deep=True),
            subtitles=[subtitle.model_copy(deep=True) for subtitle in chunk.subtitles],
            provenance=chunk.provenance.model_copy(deep=True) if chunk.provenance is not None else None,
            channels=Channels.from_schema(chunk.channels, context=context),
            breaths=[breath.model_copy(deep=True) for breath in chunk.breaths],
        )

    def to_schema(self) -> VocalMotorChunkData:
        return VocalMotorChunkData(
            id=self.id,
            speaker=self.speaker,
            start=self.start,
            duration=self.duration,
            metadata=self.metadata.model_copy(deep=True),
            subtitles=[subtitle.model_copy(deep=True) for subtitle in self.subtitles],
            provenance=self.provenance.model_copy(deep=True) if self.provenance is not None else None,
            channels=self.channels.to_schema(),
            breaths=[breath.model_copy(deep=True) for breath in self.breaths],
        )


@dataclass
class VocalMotor:
    meta: MetaData
    expression_context: ExpressionContext
    speakers: dict[str, Speaker] | SpeakerDefinitionsFileRefData | None
    chunks: list[VocalMotorChunk]

    @property
    def format(self) -> str:
        return "fither-vocal-motor-control-v1"

    @classmethod
    def from_schema(
        cls,
        control: VocalMotorControlData,
        *,
        base_dir: str | Path | None = None,
        resolve_speakers_ref: bool = False,
    ) -> "VocalMotor":
        expression_context = ExpressionContext.from_schema(control.expression_context)
        resolved = (
            resolve_speaker_definitions(control.speakers, base_dir=base_dir)
            if resolve_speakers_ref
            else inline_speakers(control.speakers)
        )
        speakers = (
            {speaker_id: Speaker.from_schema(speaker) for speaker_id, speaker in resolved.items()}
            if resolved is not None
            else (
                control.speakers.model_copy(deep=True)
                if control.speakers is not None
                else None
            )
        )
        return cls(
            meta=control.meta.model_copy(deep=True),
            expression_context=expression_context,
            speakers=speakers,
            chunks=[
                VocalMotorChunk.from_schema(chunk, context=control.expression_context)
                for chunk in control.chunks
            ],
        )

    def to_schema(self) -> VocalMotorControlData:
        if self.speakers is None:
            speaker_defs = None
        elif isinstance(self.speakers, SpeakerDefinitionsFileRefData):
            speaker_defs = self.speakers.model_copy(deep=True)
        else:
            speaker_defs = {speaker_id: speaker.to_schema() for speaker_id, speaker in self.speakers.items()}
        return VocalMotorControlData(
            meta=self.meta.model_copy(deep=True),
            expression_context=self.expression_context.to_schema(),
            speakers=speaker_defs,
            chunks=[chunk.to_schema() for chunk in self.chunks],
        )

    def to_json(self, *, indent: int | None = None) -> str:
        return self.to_schema().model_dump_json(indent=indent)


def load_score_file(
    path: str | Path,
    *,
    resolve_speakers_ref: bool = True,
) -> Score:
    score_path = Path(path)
    score = FitherScoreV2Data.model_validate_json(score_path.read_text(encoding="utf-8"))
    return Score.from_schema(
        score,
        base_dir=score_path.parent,
        resolve_speakers_ref=resolve_speakers_ref,
    )


def load_vocal_motor_file(
    path: str | Path,
    *,
    resolve_speakers_ref: bool = True,
) -> VocalMotor:
    control_path = Path(path)
    control = VocalMotorControlData.model_validate_json(control_path.read_text(encoding="utf-8"))
    return VocalMotor.from_schema(
        control,
        base_dir=control_path.parent,
        resolve_speakers_ref=resolve_speakers_ref,
    )
