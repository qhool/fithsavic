from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import sympy as sp
from sympy.parsing.sympy_parser import parse_expr

from src.core.speech_models import (
    BreathSection,
    Channels,
    ChunkMetadata,
    ChunkProvenance,
    ClackProfile,
    ClackType,
    ExpressionChannel,
    ExpressionContext,
    Jaw,
    Meta,
    NoteEvent,
    RelativePitchMapping,
    Respiration,
    Score,
    Speaker,
    Signal,
    SourceControlMapping,
    SourceSideMapping,
    SyrinxSide,
    Tongue,
    UpperTract,
    VocalMotor,
    VocalMotorClackEvent,
    VocalMotorChunk,
)
from src.progress import ProgressCallback, emit_progress


FILTER_SYMBOL = sp.Symbol("x", real=True)
FILTER_GLOBALS = {"__builtins__": {}}
FILTER_BUILTINS = {
    "Abs": sp.Abs,
    "Max": sp.Max,
    "Min": sp.Min,
}
IDENTITY_FILTER = "x"

STANDARD_TENSION_MAPPING = RelativePitchMapping(
    offset=0.48,
    degree_scale=0.055,
    octave_scale=0.12,
    alter_scale=0.03,
    clamp_min=0.08,
    clamp_max=0.95,
)
STANDARD_MEDIAL_ADDUCTION_MAPPING = RelativePitchMapping(
    offset=0.72,
    degree_scale=0.015,
    octave_scale=0.02,
    alter_scale=0.0,
    clamp_min=0.2,
    clamp_max=0.98,
)
STANDARD_LATERAL_ABDUCTION_MAPPING = RelativePitchMapping(
    offset=0.18,
    degree_scale=-0.01,
    octave_scale=-0.02,
    alter_scale=0.0,
    clamp_min=0.02,
    clamp_max=0.5,
)
STANDARD_SOURCE_MAPPING = SourceControlMapping(
    shared=SourceSideMapping(
        medial_adduction=STANDARD_MEDIAL_ADDUCTION_MAPPING,
        lateral_abduction=STANDARD_LATERAL_ABDUCTION_MAPPING,
    )
)
STANDARD_CLACK_DRIVES = {
    ClackType.HARD: 0.95,
    ClackType.SOFT: 0.55,
    ClackType.CLOSE: 0.75,
}

RESPIRATION_INPUT_ORDER = ("bias", "volume", "brightness", "roughness")
RESPIRATION_OUTPUT_ORDER = (
    "air_sac_pressure_drive",
    "expiratory_drive",
    "inspiratory_brake",
)
RESPIRATION_MATRIX = (
    (0.18, 0.70, 0.08, 0.0),
    (0.10, 0.82, 0.0, 0.10),
    (0.06, -0.10, 0.0, 0.18),
)

SYRINX_INPUT_ORDER = (
    "bias",
    "one_minus_gate",
    "gate_tension",
    "gate_medial",
    "gate_lateral",
    "gate_volume",
    "gate_noisiness",
    "gate_roughness",
)
SYRINX_OUTPUT_ORDER = (
    "labial_tension",
    "medial_adduction",
    "lateral_abduction",
)
SYRINX_MATRIX = (
    (0.02, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.08, 0.0, 1.0, 0.0, 0.12, -0.10, 0.0),
    (0.0, 0.30, 0.0, 0.0, 1.0, -0.08, 0.22, 0.08),
)

UPPER_TRACT_INPUT_ORDER = ("bias", "brightness", "color", "noisiness")
UPPER_TRACT_OUTPUT_ORDER = ("laryngeal_aperture",)
UPPER_TRACT_MATRIX = ((0.34, 0.28, 0.14, -0.24),)

TONGUE_INPUT_ORDER = (
    "bias",
    "volume",
    "brightness",
    "noisiness",
    "roughness",
    "color",
)
TONGUE_OUTPUT_ORDER = (
    "protraction",
    "retraction",
    "elevation",
    "depression",
    "arching",
    "tip_constriction",
)
TONGUE_MATRIX = (
    (0.22, 0.0, 0.0, 0.0, 0.0, 0.42),
    (0.14, 0.0, 0.0, 0.10, 0.24, 0.0),
    (0.24, 0.0, 0.48, 0.0, 0.0, 0.0),
    (0.10, 0.24, 0.0, 0.0, 0.0, 0.0),
    (0.18, 0.0, 0.18, 0.0, 0.0, 0.30),
    (0.08, 0.0, 0.0, 0.18, 0.38, 0.0),
)

JAW_INPUT_ORDER = ("bias", "roughness", "color")
JAW_OUTPUT_ORDER = ("position",)
JAW_MATRIX = ((0.24, 0.30, 0.16),)
MIN_BREATH_REST_S = 0.08
BREATH_REST_MARGIN_S = 0.02


@lru_cache(maxsize=None)
def _parse_filter_expression(expr: str) -> sp.Expr:
    return parse_expr(
        expr,
        local_dict={**FILTER_BUILTINS, "x": FILTER_SYMBOL},
        global_dict=FILTER_GLOBALS,
    )


def _signal_name(chunk_id: str, name: str) -> str:
    return f"chunk_{chunk_id}_{name}"


def _mapping_value(mapping: RelativePitchMapping, note: NoteEvent) -> float:
    value = (
        mapping.offset
        + (mapping.degree_scale * note.pitch.degree)
        + (mapping.octave_scale * note.pitch.octave)
        + (mapping.alter_scale * note.pitch.alter)
    )
    if mapping.clamp_min is not None:
        value = max(mapping.clamp_min, value)
    if mapping.clamp_max is not None:
        value = min(mapping.clamp_max, value)
    return value


def _side_mappings(
    speaker: Speaker,
    side: str,
) -> tuple[RelativePitchMapping, RelativePitchMapping, RelativePitchMapping]:
    pitch_mapping = speaker.pitch_mapping
    if side == "left":
        tension = pitch_mapping.left_tension if pitch_mapping and pitch_mapping.left_tension else None
    else:
        tension = pitch_mapping.right_tension if pitch_mapping and pitch_mapping.right_tension else None
    tension = tension or (
        pitch_mapping.shared_tension if pitch_mapping and pitch_mapping.shared_tension else None
    )
    tension = tension or STANDARD_TENSION_MAPPING

    source_mapping = speaker.source_control_mapping or STANDARD_SOURCE_MAPPING
    side_mapping = getattr(source_mapping, side) or source_mapping.shared
    medial = (
        side_mapping.medial_adduction
        if side_mapping and side_mapping.medial_adduction is not None
        else STANDARD_MEDIAL_ADDUCTION_MAPPING
    )
    lateral = (
        side_mapping.lateral_abduction
        if side_mapping and side_mapping.lateral_abduction is not None
        else STANDARD_LATERAL_ABDUCTION_MAPPING
    )
    return tension, medial, lateral


def _piecewise_from_notes(
    notes: list[NoteEvent],
    duration: float,
    *,
    active_value_for_note,
    inactive_value: float,
) -> Signal:
    boundaries = {0.0, duration}
    for note in notes:
        boundaries.add(max(0.0, min(duration, note.start)))
        boundaries.add(max(0.0, min(duration, note.start + note.duration)))

    segments: list[tuple[float, float]] = []
    ordered = sorted(boundaries)
    for boundary in ordered[:-1]:
        active_note = None
        for note in notes:
            note_end = note.start + note.duration
            if note.start <= boundary < note_end:
                active_note = note
                break
        value = inactive_value if active_note is None else active_value_for_note(active_note)
        if segments and segments[-1][1] == value:
            continue
        segments.append((boundary, round(float(value), 6)))

    if not segments:
        segments = [(0.0, round(float(inactive_value), 6))]
    return Signal.piecewise_constant(segments)


def _expression_refs(context: ExpressionContext, chunk) -> dict[ExpressionChannel, Signal]:
    refs: dict[ExpressionChannel, Signal] = {}
    for expression in chunk.expression:
        signal_name = _signal_name(chunk.id, f"expr_{expression.channel}")
        runtime_signal = expression.signal.copy()
        context.add_signal(signal_name, runtime_signal.copy())
        refs[ExpressionChannel(expression.channel)] = runtime_signal
    return refs


def _note_refs(
    context: ExpressionContext,
    chunk,
    speaker: Speaker,
    left_notes: list[NoteEvent],
    right_notes: list[NoteEvent],
) -> dict[str, Signal]:
    refs: dict[str, Signal] = {}
    for side, notes in (("left", left_notes), ("right", right_notes)):
        tension_mapping, medial_mapping, lateral_mapping = _side_mappings(speaker, side)
        gate_name = _signal_name(chunk.id, f"{side}_gate")
        tension_name = _signal_name(chunk.id, f"{side}_tension")
        medial_name = _signal_name(chunk.id, f"{side}_medial")
        lateral_name = _signal_name(chunk.id, f"{side}_lateral")

        gate_signal = _piecewise_from_notes(
            notes,
            chunk.duration,
            active_value_for_note=lambda note: 1.0,
            inactive_value=0.0,
        )
        context.add_signal(gate_name, gate_signal.copy())
        refs[f"{side}_gate"] = gate_signal

        tension_signal = _piecewise_from_notes(
            notes,
            chunk.duration,
            active_value_for_note=lambda note, mapping=tension_mapping: _mapping_value(mapping, note),
            inactive_value=tension_mapping.offset,
        )
        context.add_signal(tension_name, tension_signal.copy())
        refs[f"{side}_tension"] = tension_signal

        medial_signal = _piecewise_from_notes(
            notes,
            chunk.duration,
            active_value_for_note=lambda note, mapping=medial_mapping: _mapping_value(mapping, note),
            inactive_value=max(0.0, medial_mapping.offset * 0.25),
        )
        context.add_signal(medial_name, medial_signal.copy())
        refs[f"{side}_medial"] = medial_signal

        lateral_signal = _piecewise_from_notes(
            notes,
            chunk.duration,
            active_value_for_note=lambda note, mapping=lateral_mapping: _mapping_value(mapping, note),
            inactive_value=min(1.0, max(0.05, lateral_mapping.offset + 0.15)),
        )
        context.add_signal(lateral_name, lateral_signal.copy())
        refs[f"{side}_lateral"] = lateral_signal
    return refs


@dataclass
class TransformState:
    chunk: object
    speaker: Speaker
    context: ExpressionContext
    expression_refs: dict[ExpressionChannel, Signal]
    note_refs: dict[str, Signal]
    _cache: dict[tuple[str, str | None], Signal] = field(default_factory=dict)

    def resolve_input(self, name: str, *, side: str | None = None) -> Signal:
        key = (name, side)
        if key in self._cache:
            return self._cache[key]

        signal = self._resolve_input(name, side=side)
        self._cache[key] = signal
        return signal

    def _resolve_input(self, name: str, *, side: str | None = None) -> Signal:
        if name == "bias":
            return Signal.constant(1.0)

        if name in {channel.value for channel in ExpressionChannel}:
            return self.expression_refs.get(ExpressionChannel(name), Signal.constant(0.0))

        if side is not None and name in {"gate", "tension", "medial", "lateral"}:
            return self.note_refs[f"{side}_{name}"]

        if name == "one_minus_gate":
            return Signal.constant(1.0) - self.resolve_input("gate", side=side)
        if name == "gate_tension":
            return self.resolve_input("gate", side=side) * self.resolve_input("tension", side=side)
        if name == "gate_medial":
            return self.resolve_input("gate", side=side) * self.resolve_input("medial", side=side)
        if name == "gate_lateral":
            return self.resolve_input("gate", side=side) * self.resolve_input("lateral", side=side)
        if name == "gate_volume":
            return self.resolve_input("gate", side=side) * self.resolve_input("volume")
        if name == "gate_noisiness":
            return self.resolve_input("gate", side=side) * self.resolve_input("noisiness")
        if name == "gate_roughness":
            return self.resolve_input("gate", side=side) * self.resolve_input("roughness")

        raise KeyError(f"unknown transform input '{name}'")


class SignalTransform:
    target: str

    def apply(self, state: TransformState) -> dict[str, Signal]:
        raise NotImplementedError


@dataclass(frozen=True)
class MatrixSignalTransform(SignalTransform):
    target: str
    input_order: tuple[str, ...]
    output_order: tuple[str, ...]
    coefficients: tuple[tuple[float, ...], ...]
    side: str | None = None
    input_filters: dict[str, str] = field(default_factory=dict)
    output_filters: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.output_order) != len(self.coefficients):
            raise ValueError("output_order length must match coefficient row count")
        for row in self.coefficients:
            if len(row) != len(self.input_order):
                raise ValueError("each coefficient row must match input_order length")

    def apply(self, state: TransformState) -> dict[str, Signal]:
        filtered_inputs = {
            name: self._apply_filter(
                state.resolve_input(name, side=self.side),
                self.input_filters.get(name, IDENTITY_FILTER),
            )
            for name in self.input_order
        }
        outputs: dict[str, Signal] = {}
        for output_name, row in zip(self.output_order, self.coefficients):
            mixed = self._weighted_sum(row, filtered_inputs)
            outputs[output_name] = self._apply_filter(
                mixed,
                self.output_filters.get(output_name, IDENTITY_FILTER),
            )
        return outputs

    def _weighted_sum(
        self,
        row: tuple[float, ...],
        filtered_inputs: dict[str, Signal],
    ) -> Signal:
        terms: list[Signal] = []
        for input_name, coefficient in zip(self.input_order, row):
            if coefficient == 0:
                continue
            input_signal = filtered_inputs[input_name]
            terms.append(input_signal if coefficient == 1 else input_signal * coefficient)

        if not terms:
            return Signal.constant(0.0)

        total = terms[0]
        for term in terms[1:]:
            total = total + term
        return total

    @staticmethod
    def _apply_filter(signal: Signal, filter_expr: str) -> Signal:
        if filter_expr == IDENTITY_FILTER:
            return signal.copy()
        parsed = _parse_filter_expression(filter_expr)
        return signal.apply(lambda expr: sp.simplify(parsed.subs(FILTER_SYMBOL, expr)))


STANDARD_SIGNAL_TRANSFORMS: tuple[MatrixSignalTransform, ...] = (
    MatrixSignalTransform(
        target="respiration",
        input_order=RESPIRATION_INPUT_ORDER,
        output_order=RESPIRATION_OUTPUT_ORDER,
        coefficients=RESPIRATION_MATRIX,
    ),
    MatrixSignalTransform(
        target="syrinx_left",
        side="left",
        input_order=SYRINX_INPUT_ORDER,
        output_order=SYRINX_OUTPUT_ORDER,
        coefficients=SYRINX_MATRIX,
    ),
    MatrixSignalTransform(
        target="syrinx_right",
        side="right",
        input_order=SYRINX_INPUT_ORDER,
        output_order=SYRINX_OUTPUT_ORDER,
        coefficients=SYRINX_MATRIX,
    ),
    MatrixSignalTransform(
        target="upper_tract",
        input_order=UPPER_TRACT_INPUT_ORDER,
        output_order=UPPER_TRACT_OUTPUT_ORDER,
        coefficients=UPPER_TRACT_MATRIX,
    ),
    MatrixSignalTransform(
        target="tongue",
        input_order=TONGUE_INPUT_ORDER,
        output_order=TONGUE_OUTPUT_ORDER,
        coefficients=TONGUE_MATRIX,
    ),
    MatrixSignalTransform(
        target="jaw",
        input_order=JAW_INPUT_ORDER,
        output_order=JAW_OUTPUT_ORDER,
        coefficients=JAW_MATRIX,
    ),
)


@dataclass
class ScoreToVocalMotorOptions:
    upper_note_side: str = "left"
    translated_tag: str | None = "translated_from_score"


def _clack_drive(clack_type: ClackType, profile: ClackProfile | None) -> float:
    base = STANDARD_CLACK_DRIVES[clack_type]
    closure_profile = getattr(profile, clack_type.value) if profile is not None else None
    if closure_profile is not None:
        base *= closure_profile.hardness_scale
    return max(0.0, min(1.0, base))


def _chunk_provenance(chunk) -> ChunkProvenance:
    provenance = chunk.provenance if chunk.provenance is not None else ChunkProvenance()
    provenance = provenance.model_copy(deep=True)
    provenance.source_chunk_id = chunk.id
    provenance.stage = "score_to_vocal_motor"
    return provenance


def _merged_note_intervals(*note_groups: list[NoteEvent], duration: float) -> list[tuple[float, float]]:
    intervals: list[tuple[float, float]] = []
    for notes in note_groups:
        for note in notes:
            start = max(0.0, min(duration, note.start))
            end = max(start, min(duration, note.start + note.duration))
            if end > start:
                intervals.append((start, end))
    if not intervals:
        return []
    intervals.sort()
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        previous_start, previous_end = merged[-1]
        if start <= previous_end:
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))
    return merged


def _rest_intervals(*note_groups: list[NoteEvent], duration: float) -> list[tuple[float, float]]:
    rests: list[tuple[float, float]] = []
    cursor = 0.0
    for start, end in _merged_note_intervals(*note_groups, duration=duration):
        if start > cursor:
            rests.append((cursor, start))
        cursor = max(cursor, end)
    if cursor < duration:
        rests.append((cursor, duration))
    return rests


def _chunk_breath_candidates(
    chunk,
    speaker: Speaker,
    left_notes: list[NoteEvent],
    right_notes: list[NoteEvent],
) -> list[tuple[float, float]]:
    profile = speaker.breath_profile
    if profile is None:
        return []

    minimum_rest = max(MIN_BREATH_REST_S, min(profile.section_s * 0.7, 0.16))
    candidates: list[tuple[float, float]] = []
    for rest_start, rest_end in _rest_intervals(left_notes, right_notes, duration=chunk.duration):
        rest_duration = rest_end - rest_start
        if rest_duration < minimum_rest:
            continue
        candidates.append((rest_start, rest_end))
    return candidates


def _assign_breaths_to_chunks(
    chunks: list[VocalMotorChunk],
    *,
    speakers: dict[str, Speaker] | object | None,
    candidate_windows: dict[str, list[tuple[float, float]]],
) -> None:
    if not isinstance(speakers, dict):
        return

    for speaker_id, speaker in speakers.items():
        profile = speaker.breath_profile
        if profile is None:
            continue

        speaker_chunks = [chunk for chunk in chunks if chunk.speaker == speaker_id]
        if not speaker_chunks:
            continue

        next_due_abs = speaker_chunks[0].start + profile.cadence_s
        for chunk in speaker_chunks:
            for rest_start, rest_end in candidate_windows.get(chunk.id, ()):
                absolute_rest_end = chunk.start + rest_end
                if absolute_rest_end < next_due_abs:
                    continue

                usable_duration = min(
                    profile.section_s,
                    max(0.0, (rest_end - rest_start) - (2.0 * BREATH_REST_MARGIN_S)),
                )
                if usable_duration <= 0:
                    continue

                earliest_local_start = max(rest_start + BREATH_REST_MARGIN_S, next_due_abs - chunk.start)
                latest_local_start = rest_end - BREATH_REST_MARGIN_S - usable_duration
                if latest_local_start < earliest_local_start:
                    continue
                local_start = earliest_local_start
                chunk.breaths.append(
                    BreathSection(
                        start=round(local_start, 6),
                        duration=round(usable_duration, 6),
                        drive=round(float(profile.volume), 6),
                        nasal_fraction=round(float(profile.nasal_fraction), 6),
                    )
                )
                next_due_abs = chunk.start + local_start + profile.cadence_s
                break


def _breath_gap_channels() -> Channels:
    return Channels(
        respiration=Respiration(
            air_sac_pressure_drive=Signal.constant(0.08),
            expiratory_drive=Signal.constant(0.0),
            inspiratory_brake=Signal.constant(0.0),
        ),
        syrinx_left=SyrinxSide(
            labial_tension=Signal.constant(0.02),
            medial_adduction=Signal.constant(0.08),
            lateral_abduction=Signal.constant(0.32),
        ),
        syrinx_right=SyrinxSide(
            labial_tension=Signal.constant(0.02),
            medial_adduction=Signal.constant(0.08),
            lateral_abduction=Signal.constant(0.32),
        ),
        upper_tract=UpperTract(
            laryngeal_aperture=Signal.constant(0.8),
        ),
        tongue=Tongue(
            protraction=Signal.constant(0.18),
            retraction=Signal.constant(0.18),
            elevation=Signal.constant(0.14),
            depression=Signal.constant(0.14),
            arching=Signal.constant(0.16),
            tip_constriction=Signal.constant(0.08),
        ),
        jaw=Jaw(
            position=Signal.constant(0.14),
            clacks=[],
        ),
    )


def _insert_breath_gap_chunks(
    chunks: list[VocalMotorChunk],
    *,
    speakers: dict[str, Speaker] | object | None,
) -> list[VocalMotorChunk]:
    if not isinstance(speakers, dict):
        return chunks

    expanded: list[VocalMotorChunk] = []
    chunks_by_speaker: dict[str, list[VocalMotorChunk]] = {}
    for chunk in chunks:
        chunks_by_speaker.setdefault(chunk.speaker, []).append(chunk)

    gap_chunk_index = 0
    for speaker_id, speaker_chunks in chunks_by_speaker.items():
        speaker = speakers.get(speaker_id)
        profile = speaker.breath_profile if speaker is not None else None
        ordered = sorted(speaker_chunks, key=lambda chunk: chunk.start)
        expanded.extend(ordered)
        if profile is None or len(ordered) < 2:
            continue

        next_due_abs = ordered[0].start + profile.cadence_s
        for previous, current in zip(ordered, ordered[1:]):
            gap_start = previous.start + previous.duration
            gap_end = current.start
            gap_duration = gap_end - gap_start
            minimum_gap = max(MIN_BREATH_REST_S, min(profile.section_s * 0.7, 0.16))
            if gap_duration < minimum_gap:
                continue
            if gap_end < next_due_abs:
                continue

            usable_duration = min(
                profile.section_s,
                max(0.0, gap_duration - (2.0 * BREATH_REST_MARGIN_S)),
            )
            if usable_duration <= 0:
                continue

            gap_chunk_index += 1
            local_start = max(BREATH_REST_MARGIN_S, next_due_abs - gap_start)
            latest_local_start = gap_duration - BREATH_REST_MARGIN_S - usable_duration
            if latest_local_start < local_start:
                continue

            breath_chunk = VocalMotorChunk(
                id=f"breath_{speaker_id}_{gap_chunk_index}",
                speaker=speaker_id,
                start=gap_start,
                duration=gap_duration,
                metadata=ChunkMetadata(
                    tags=["translated_from_score", "generated_breath_gap"],
                    attrs={"kind": "breath_gap"},
                ),
                subtitles=[],
                provenance=ChunkProvenance(
                    source_chunk_id=previous.id,
                    stage="score_to_vocal_motor",
                ),
                channels=_breath_gap_channels(),
                breaths=[
                    BreathSection(
                        start=round(local_start, 6),
                        duration=round(usable_duration, 6),
                        drive=round(float(profile.volume), 6),
                        nasal_fraction=round(float(profile.nasal_fraction), 6),
                    )
                ],
            )
            expanded.append(breath_chunk)
            next_due_abs = gap_start + local_start + profile.cadence_s

    return sorted(expanded, key=lambda chunk: (chunk.start, chunk.id))


def _apply_transforms(state: TransformState) -> dict[str, dict[str, Signal]]:
    return {transform.target: transform.apply(state) for transform in STANDARD_SIGNAL_TRANSFORMS}


def translate_score_to_vocal_motor(
    score,
    *,
    options: ScoreToVocalMotorOptions | None = None,
    progress_callback: ProgressCallback | None = None,
):
    options = options or ScoreToVocalMotorOptions()
    runtime_score = Score.from_schema(score) if not isinstance(score, Score) else score
    context = runtime_score.expression_context

    if isinstance(runtime_score.speakers, dict):
        speakers = dict(runtime_score.speakers)
    else:
        speakers = runtime_score.speakers

    chunks: list[VocalMotorChunk] = []
    breath_candidates: dict[str, list[tuple[float, float]]] = {}
    total_chunks = max(1, len(runtime_score.chunks))
    emit_progress(
        progress_callback,
        stage="vocal-motor",
        percent=0.0,
        absolute=f"0/{total_chunks} chunks",
        detail="initializing",
    )
    for chunk in runtime_score.chunks:
        speaker = speakers[chunk.speaker] if isinstance(speakers, dict) else Speaker.create(id=chunk.speaker)
        if options.upper_note_side == "left":
            left_notes = chunk.upper_notes
            right_notes = chunk.lower_notes
        else:
            left_notes = chunk.lower_notes
            right_notes = chunk.upper_notes

        state = TransformState(
            chunk=chunk,
            speaker=speaker,
            context=context,
            expression_refs=_expression_refs(context, chunk),
            note_refs=_note_refs(context, chunk, speaker, left_notes, right_notes),
        )
        transformed = _apply_transforms(state)
        breath_candidates[chunk.id] = _chunk_breath_candidates(chunk, speaker, left_notes, right_notes)

        metadata = chunk.metadata.model_copy(deep=True)
        if options.translated_tag and options.translated_tag not in metadata.tags:
            metadata.tags.append(options.translated_tag)

        chunks.append(
            VocalMotorChunk(
                id=chunk.id,
                speaker=chunk.speaker,
                start=chunk.start,
                duration=chunk.duration,
                metadata=metadata,
                subtitles=[subtitle.model_copy(deep=True) for subtitle in chunk.subtitles],
                provenance=_chunk_provenance(chunk),
                channels=Channels(
                    respiration=Respiration(**transformed["respiration"]),
                    syrinx_left=SyrinxSide(**transformed["syrinx_left"]),
                    syrinx_right=SyrinxSide(**transformed["syrinx_right"]),
                    upper_tract=UpperTract(**transformed["upper_tract"]),
                    tongue=Tongue(**transformed["tongue"]),
                    jaw=Jaw(
                        position=transformed["jaw"]["position"],
                        clacks=[
                            VocalMotorClackEvent(
                                t=clack.start,
                                closure_drive=_clack_drive(clack.clack_type, speaker.clack_profile),
                            )
                            for clack in chunk.clacks
                        ],
                    ),
                ),
                breaths=[],
            )
        )
        emit_progress(
            progress_callback,
            stage="vocal-motor",
            percent=(100.0 * len(chunks) / total_chunks),
            absolute=f"{len(chunks)}/{total_chunks} chunks",
            detail=f"{chunk.speaker} {chunk.id}",
        )

    _assign_breaths_to_chunks(
        chunks,
        speakers=speakers,
        candidate_windows=breath_candidates,
    )

    chunks = _insert_breath_gap_chunks(
        chunks,
        speakers=speakers,
    )
    emit_progress(
        progress_callback,
        stage="vocal-motor",
        percent=100.0,
        absolute=f"{len(runtime_score.chunks)}/{total_chunks} chunks",
        detail=f"{len(chunks)} vocal chunks",
    )

    return VocalMotor(
        meta=Meta(),
        expression_context=context,
        speakers=speakers if isinstance(speakers, dict) else speakers,
        chunks=chunks,
    )
