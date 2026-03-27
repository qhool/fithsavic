from __future__ import annotations

from dataclasses import dataclass

from src.speech_models import (
    Channels,
    ChunkProvenance,
    ClackEvent as ScoreClackEvent,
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
    SpeakerFileRef,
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


DEFAULT_TENSION_MAPPING = RelativePitchMapping(
    offset=0.48,
    degree_scale=0.055,
    octave_scale=0.12,
    alter_scale=0.03,
    clamp_min=0.08,
    clamp_max=0.95,
)
DEFAULT_MEDIAL_ADDUCTION_MAPPING = RelativePitchMapping(
    offset=0.72,
    degree_scale=0.015,
    octave_scale=0.02,
    alter_scale=0.0,
    clamp_min=0.2,
    clamp_max=0.98,
)
DEFAULT_LATERAL_ABDUCTION_MAPPING = RelativePitchMapping(
    offset=0.18,
    degree_scale=-0.01,
    octave_scale=-0.02,
    alter_scale=0.0,
    clamp_min=0.02,
    clamp_max=0.5,
)
DEFAULT_SOURCE_MAPPING = SourceControlMapping(
    shared=SourceSideMapping(
        medial_adduction=DEFAULT_MEDIAL_ADDUCTION_MAPPING,
        lateral_abduction=DEFAULT_LATERAL_ABDUCTION_MAPPING,
    )
)
DEFAULT_CLACK_DRIVES = {
    ClackType.HARD: 0.95,
    ClackType.SOFT: 0.55,
    ClackType.CLOSE: 0.75,
}


@dataclass
class ScoreToVocalMotorOptions:
    upper_note_side: str = "left"
    translated_tag: str | None = "translated_from_score"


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


def _side_mappings(speaker: Speaker, side: str) -> tuple[RelativePitchMapping, RelativePitchMapping, RelativePitchMapping]:
    pitch_mapping = speaker.pitch_mapping
    if side == "left":
        tension = pitch_mapping.left_tension if pitch_mapping and pitch_mapping.left_tension else None
    else:
        tension = pitch_mapping.right_tension if pitch_mapping and pitch_mapping.right_tension else None
    tension = tension or (pitch_mapping.shared_tension if pitch_mapping and pitch_mapping.shared_tension else None)
    tension = tension or DEFAULT_TENSION_MAPPING

    source_mapping = speaker.source_control_mapping or DEFAULT_SOURCE_MAPPING
    side_mapping = getattr(source_mapping, side) or source_mapping.shared
    medial = (
        side_mapping.medial_adduction
        if side_mapping and side_mapping.medial_adduction is not None
        else DEFAULT_MEDIAL_ADDUCTION_MAPPING
    )
    lateral = (
        side_mapping.lateral_abduction
        if side_mapping and side_mapping.lateral_abduction is not None
        else DEFAULT_LATERAL_ABDUCTION_MAPPING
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
        refs[ExpressionChannel(expression.channel)] = context.add_signal(signal_name, expression.signal.copy())
    return refs


def _note_refs(context: ExpressionContext, chunk, speaker, left_notes: list[NoteEvent], right_notes: list[NoteEvent]) -> dict[str, Signal]:
    refs: dict[str, Signal] = {}
    for side, notes in (("left", left_notes), ("right", right_notes)):
        tension_mapping, medial_mapping, lateral_mapping = _side_mappings(speaker, side)
        gate_name = _signal_name(chunk.id, f"{side}_gate")
        tension_name = _signal_name(chunk.id, f"{side}_tension")
        medial_name = _signal_name(chunk.id, f"{side}_medial")
        lateral_name = _signal_name(chunk.id, f"{side}_lateral")

        refs[f"{side}_gate"] = context.add_signal(
            gate_name,
            _piecewise_from_notes(notes, chunk.duration, active_value_for_note=lambda note: 1.0, inactive_value=0.0),
        )
        refs[f"{side}_tension"] = context.add_signal(
            tension_name,
            _piecewise_from_notes(
                notes,
                chunk.duration,
                active_value_for_note=lambda note, mapping=tension_mapping: _mapping_value(mapping, note),
                inactive_value=tension_mapping.offset,
            ),
        )
        refs[f"{side}_medial"] = context.add_signal(
            medial_name,
            _piecewise_from_notes(
                notes,
                chunk.duration,
                active_value_for_note=lambda note, mapping=medial_mapping: _mapping_value(mapping, note),
                inactive_value=max(0.0, medial_mapping.offset * 0.25),
            ),
        )
        refs[f"{side}_lateral"] = context.add_signal(
            lateral_name,
            _piecewise_from_notes(
                notes,
                chunk.duration,
                active_value_for_note=lambda note, mapping=lateral_mapping: _mapping_value(mapping, note),
                inactive_value=min(1.0, max(0.05, lateral_mapping.offset + 0.15)),
            ),
        )
    return refs


def _expr_or_zero(expr_refs: dict[ExpressionChannel, Signal], channel: ExpressionChannel) -> Signal:
    return expr_refs.get(channel, Signal.constant(0.0))


def _clack_drive(clack_type: ClackType, profile: ClackProfile | None) -> float:
    base = DEFAULT_CLACK_DRIVES[clack_type]
    closure_profile = getattr(profile, clack_type.value) if profile is not None else None
    if closure_profile is not None:
        base *= closure_profile.hardness_scale
    return max(0.0, min(1.0, base))


def _build_respiration(expr_refs: dict[ExpressionChannel, Signal]) -> Respiration:
    volume = _expr_or_zero(expr_refs, ExpressionChannel.VOLUME)
    brightness = _expr_or_zero(expr_refs, ExpressionChannel.BRIGHTNESS)
    roughness = _expr_or_zero(expr_refs, ExpressionChannel.ROUGHNESS)
    return Respiration(
        air_sac_pressure_drive=Signal.constant(0.18) + (volume * 0.70) + (brightness * 0.08),
        expiratory_drive=Signal.constant(0.10) + (volume * 0.82) + (roughness * 0.10),
        inspiratory_brake=Signal.constant(0.06) + (roughness * 0.18) - (volume * 0.10),
    )


def _build_syrinx_side(
    side: str,
    expr_refs: dict[ExpressionChannel, Signal],
    note_refs: dict[str, Signal],
) -> SyrinxSide:
    volume = _expr_or_zero(expr_refs, ExpressionChannel.VOLUME)
    noisiness = _expr_or_zero(expr_refs, ExpressionChannel.NOISINESS)
    roughness = _expr_or_zero(expr_refs, ExpressionChannel.ROUGHNESS)
    gate = note_refs[f"{side}_gate"]
    tension = note_refs[f"{side}_tension"]
    medial = note_refs[f"{side}_medial"]
    lateral = note_refs[f"{side}_lateral"]
    return SyrinxSide(
        labial_tension=Signal.constant(0.02) + (gate * tension),
        medial_adduction=((Signal.constant(1.0) - gate) * 0.08) + (gate * (medial + (volume * 0.12) - (noisiness * 0.10))),
        lateral_abduction=((Signal.constant(1.0) - gate) * 0.30) + (gate * (lateral + (noisiness * 0.22) + (roughness * 0.08) - (volume * 0.08))),
    )


def _build_upper_tract(expr_refs: dict[ExpressionChannel, Signal]) -> UpperTract:
    brightness = _expr_or_zero(expr_refs, ExpressionChannel.BRIGHTNESS)
    noisiness = _expr_or_zero(expr_refs, ExpressionChannel.NOISINESS)
    color = _expr_or_zero(expr_refs, ExpressionChannel.COLOR)
    return UpperTract(
        laryngeal_aperture=Signal.constant(0.34) + (brightness * 0.28) + (color * 0.14) - (noisiness * 0.24)
    )


def _build_tongue(expr_refs: dict[ExpressionChannel, Signal]) -> Tongue:
    volume = _expr_or_zero(expr_refs, ExpressionChannel.VOLUME)
    brightness = _expr_or_zero(expr_refs, ExpressionChannel.BRIGHTNESS)
    noisiness = _expr_or_zero(expr_refs, ExpressionChannel.NOISINESS)
    roughness = _expr_or_zero(expr_refs, ExpressionChannel.ROUGHNESS)
    color = _expr_or_zero(expr_refs, ExpressionChannel.COLOR)
    return Tongue(
        protraction=Signal.constant(0.22) + (color * 0.42),
        retraction=Signal.constant(0.14) + (roughness * 0.24) + (noisiness * 0.10),
        elevation=Signal.constant(0.24) + (brightness * 0.48),
        depression=Signal.constant(0.10) + (volume * 0.24),
        arching=Signal.constant(0.18) + (color * 0.30) + (brightness * 0.18),
        tip_constriction=Signal.constant(0.08) + (roughness * 0.38) + (noisiness * 0.18),
    )


def _build_jaw(chunk, expr_refs: dict[ExpressionChannel, Signal], speaker) -> Jaw:
    roughness = _expr_or_zero(expr_refs, ExpressionChannel.ROUGHNESS)
    color = _expr_or_zero(expr_refs, ExpressionChannel.COLOR)
    return Jaw(
        position=Signal.constant(0.24) + (roughness * 0.30) + (color * 0.16),
        clacks=[
            VocalMotorClackEvent(
                t=clack.start,
                closure_drive=_clack_drive(clack.clack_type, speaker.clack_profile),
            )
            for clack in chunk.clacks
        ],
    )


def _chunk_provenance(chunk) -> ChunkProvenance:
    provenance = chunk.provenance if chunk.provenance is not None else ChunkProvenance()
    provenance = provenance.model_copy(deep=True)
    provenance.source_chunk_id = chunk.id
    provenance.stage = "score_to_vocal_motor"
    return provenance


def translate_score_to_vocal_motor(score, *, options: ScoreToVocalMotorOptions | None = None):
    options = options or ScoreToVocalMotorOptions()
    runtime_score = Score.from_schema(score) if not isinstance(score, Score) else score
    context = runtime_score.expression_context

    if isinstance(runtime_score.speakers, dict):
        speakers = {speaker_id: speaker for speaker_id, speaker in runtime_score.speakers.items()}
    else:
        speakers = runtime_score.speakers

    chunks: list[VocalMotorChunk] = []
    for chunk in runtime_score.chunks:
        speaker = (
            speakers[chunk.speaker]
            if isinstance(speakers, dict)
            else Speaker.create(id=chunk.speaker)
        )
        if options.upper_note_side == "left":
            left_notes = chunk.upper_notes
            right_notes = chunk.lower_notes
        else:
            left_notes = chunk.lower_notes
            right_notes = chunk.upper_notes

        expr_refs = _expression_refs(context, chunk)
        note_refs = _note_refs(context, chunk, speaker, left_notes, right_notes)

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
                    respiration=_build_respiration(expr_refs),
                    syrinx_left=_build_syrinx_side("left", expr_refs, note_refs),
                    syrinx_right=_build_syrinx_side("right", expr_refs, note_refs),
                    upper_tract=_build_upper_tract(expr_refs),
                    tongue=_build_tongue(expr_refs),
                    jaw=_build_jaw(chunk, expr_refs, speaker),
                ),
            )
        )

    runtime_vocal_motor = VocalMotor(
        meta=Meta(),
        expression_context=context,
        speakers=speakers if isinstance(speakers, dict) else speakers,
        chunks=chunks,
    )
    return runtime_vocal_motor
