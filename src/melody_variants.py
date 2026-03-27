from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Sequence

from src.speech_models import (
    CharacteristicTune,
    ChunkMetadata,
    ClackEvent,
    ClackTimbre,
    ClackType,
    EqualScale,
    ExpressionContext,
    NoteEvent,
    RelativePitchRef,
    Score,
    ScoreChunk,
    ScoreGlobal,
    Speaker,
    TuneAnchorPoint,
    WhistleTimbre,
)
from src.tune_variation import TuneVariationProfile, vary_tune


BASE_MELODY: list[int] = [
    64, 62, 60, 62, 64, 64, 64,
    62, 62, 62, 64, 67, 67,
    64, 62, 60, 62, 64, 64, 64, 64,
    62, 62, 64, 62, 60,
]

BASE_DURATIONS: list[int] = [
    1, 1, 1, 1, 1, 1, 2,
    1, 1, 2, 1, 1, 2,
    1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 3,
]

PHRASE_SPANS = [(0, 7), (7, 13), (13, 21), (21, 26)]
WIDTH_INTERVALS = {0: 0, 1: 3, 2: 5, 3: 7, 4: 12}


@dataclass(frozen=True)
class MelodyRenderOptions:
    tempo_bpm: float = 96.0
    ticks_per_beat: int = 240
    note_gap_ticks: int = 12
    variant_gap_ticks: int = 240
    speaker_id: str = "S1"
    speaker_name: str = "MelodyVoice"
    instrument: str = "oboe"
    channel: int = 1
    base_register_midi: int = 72
    scale_pitch_classes: Sequence[int] = (0, 2, 4, 5, 7, 9, 11)


def base_melody_tune() -> CharacteristicTune:
    return tune_from_melody(
        BASE_MELODY,
        BASE_DURATIONS,
        class_id="MARY",
        contour="level",
        terminal="low",
        range_name="narrow",
        timing="aligned",
        gap_units=0.0,
    )


def interpolate_tune_midi(tune: CharacteristicTune, rel_pos: float) -> int:
    if not tune.anchor_points:
        return 84
    if rel_pos <= tune.anchor_points[0].pos:
        return tune.anchor_points[0].upper_midi
    if rel_pos >= tune.anchor_points[-1].pos:
        return tune.anchor_points[-1].upper_midi

    for left, right in zip(tune.anchor_points, tune.anchor_points[1:]):
        if left.pos <= rel_pos <= right.pos:
            span = max(right.pos - left.pos, 1e-6)
            t = (rel_pos - left.pos) / span
            midi = left.upper_midi + (right.upper_midi - left.upper_midi) * t
            return int(round(midi))
    return tune.anchor_points[-1].upper_midi


def tune_from_melody(
    melody: Sequence[int],
    durations: Sequence[int],
    *,
    class_id: str,
    contour: str,
    terminal: str,
    range_name: str,
    timing: str,
    gap_units: float = 0.0,
) -> CharacteristicTune:
    if len(melody) != len(durations):
        raise ValueError("melody and durations must have the same length")
    if not melody:
        raise ValueError("melody must not be empty")

    total = sum(durations) + max(0, len(durations) - 1) * gap_units
    elapsed = 0.0
    points: list[TuneAnchorPoint] = []
    edge = min(0.01, 0.25 / max(total, 1.0))
    for index, (note, duration) in enumerate(zip(melody, durations)):
        start = elapsed
        end = start + duration
        start_pos = max(0.0, min(1.0, start / total))
        hold_end_pos = max(start_pos, min(1.0, (end - edge) / total))
        if not points:
            points.append(TuneAnchorPoint(pos=0.0, upper_midi=int(note)))
        else:
            boundary_pos = max(points[-1].pos + 1e-6, start_pos)
            points.append(TuneAnchorPoint(pos=min(1.0, boundary_pos), upper_midi=int(note)))
        points.append(TuneAnchorPoint(pos=hold_end_pos, upper_midi=int(note)))
        elapsed = end
        if index < len(durations) - 1:
            elapsed += gap_units

    points[-1] = TuneAnchorPoint(pos=1.0, upper_midi=points[-1].upper_midi)

    return CharacteristicTune(
        class_=class_id,
        contour=contour,
        terminal=terminal,
        range_=range_name,
        timing=timing,
        anchor_points=points,
        mood_cluster="[[.]]",
    )


def build_melody_variant_score(
    profile: TuneVariationProfile,
    *,
    variant_count: int = 6,
    seed: int | None = None,
    options: MelodyRenderOptions | None = None,
) -> Score:
    options = options or MelodyRenderOptions()
    note_gap_units = options.note_gap_ticks / options.ticks_per_beat
    scale_notes = _scale_notes(
        options.base_register_midi - 24,
        options.base_register_midi + 36,
        options.scale_pitch_classes,
    )
    base_tune = tune_from_melody(
        BASE_MELODY,
        BASE_DURATIONS,
        class_id="MARY",
        contour="level",
        terminal="low",
        range_name="narrow",
        timing="aligned",
        gap_units=note_gap_units,
    )
    variants = [base_tune]
    if variant_count > 1:
        variants.extend(
            _generate_melodic_variants(
                base_tune,
                profile,
                variant_count - 1,
                scale_pitch_classes=options.scale_pitch_classes,
                gap_units=note_gap_units,
                seed=seed,
            )
        )

    speaker = Speaker.create(
        id=options.speaker_id,
        name=options.speaker_name,
        channel=options.channel,
        instrument=options.instrument,
        base_register_midi=options.base_register_midi,
        characteristic_tune=base_tune,
        whistle_timbre=WhistleTimbre(attack_ms=35, release_ms=90, vibrato_cents=6, vibrato_hz=5.0),
        clack_timbre=ClackTimbre(instrument="woodblock", hard_midi=76, soft_midi=77, gain_db=-8),
    )

    chunks: list[ScoreChunk] = []
    sec_per_tick = 60.0 / (options.tempo_bpm * options.ticks_per_beat)
    start_tick = 0
    for index, tune in enumerate(variants):
        chunk = _variant_to_chunk(
            tune,
            options=options,
            scale_notes=scale_notes,
            start_tick=start_tick,
            chunk_id=f"melody_{index + 1}",
            chunk_label="Melody base" if index == 0 else f"Melody variant {index}",
        )
        chunks.append(chunk)
        duration_ticks = _variant_duration_ticks(options)
        start_tick += duration_ticks + options.variant_gap_ticks

    return Score(
        global_=ScoreGlobal(
            scale=EqualScale(kind="equal", divisions=12, names=["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"])
        ),
        expression_context=ExpressionContext(),
        speakers={options.speaker_id: speaker},
        chunks=chunks,
    )


def _variant_duration_ticks(options: MelodyRenderOptions) -> int:
    return sum(beat * options.ticks_per_beat for beat in BASE_DURATIONS) + max(
        0, len(BASE_DURATIONS) - 1
    ) * options.note_gap_ticks


def _variant_to_chunk(
    tune: CharacteristicTune,
    *,
    options: MelodyRenderOptions,
    scale_notes: Sequence[int],
    start_tick: int,
    chunk_id: str,
    chunk_label: str,
) -> ScoreChunk:
    sec_per_tick = 60.0 / (options.tempo_bpm * options.ticks_per_beat)
    cursor = 0
    upper_notes: list[NoteEvent] = []
    lower_notes: list[NoteEvent] = []
    clacks: list[ClackEvent] = []

    for index, beats in enumerate(BASE_DURATIONS):
        duration_ticks = beats * options.ticks_per_beat
        midpoint = cursor + duration_ticks / 2
        rel_pos = midpoint / max(_variant_duration_ticks(options), 1)
        upper_midi = interpolate_tune_midi(tune, rel_pos)
        upper_midi = scale_notes[_nearest_scale_index(upper_midi, scale_notes)]
        upper_degree = upper_midi - options.base_register_midi
        interval = WIDTH_INTERVALS[0]
        lower_degree = upper_degree - interval
        start_seconds = cursor * sec_per_tick
        duration_seconds = duration_ticks * sec_per_tick

        upper_notes.append(
            NoteEvent(
                start=start_seconds,
                duration=duration_seconds,
                pitch=RelativePitchRef(degree=upper_degree),
            )
        )
        lower_notes.append(
            NoteEvent(
                start=start_seconds,
                duration=duration_seconds,
                pitch=RelativePitchRef(degree=lower_degree),
            )
        )
        clacks.append(ClackEvent(start=start_seconds, clack_type=ClackType.SOFT))

        cursor += duration_ticks
        if index < len(BASE_DURATIONS) - 1:
            cursor += options.note_gap_ticks

    duration = _variant_duration_ticks(options) * sec_per_tick
    return ScoreChunk(
        id=chunk_id,
        speaker=options.speaker_id,
        start=start_tick * sec_per_tick,
        duration=duration,
        metadata=ChunkMetadata(),
        subtitles=[],
        provenance=None,
        upper_notes=upper_notes,
        lower_notes=lower_notes,
        clacks=clacks,
        expression=[],
    )


def _generate_melodic_variants(
    base_tune: CharacteristicTune,
    profile: TuneVariationProfile,
    count: int,
    *,
    scale_pitch_classes: Sequence[int],
    gap_units: float,
    seed: int | None = None,
) -> list[CharacteristicTune]:
    rng = random.Random(seed)
    variants: list[CharacteristicTune] = []
    scale_notes = _scale_notes(
        profile.min_upper_midi - 12,
        profile.max_upper_midi + 12,
        scale_pitch_classes,
    )
    for _ in range(count):
        melody = list(BASE_MELODY)
        melody = _transpose_melody(melody, scale_notes, rng)
        melody = _shape_phrases(melody, scale_notes, rng)
        melody = _decorate_repeats(melody, scale_notes, rng)
        melody = _vary_cadences(melody, scale_notes, rng)
        melody = _clamp_and_limit_jumps(melody, scale_notes, profile)
        candidate = tune_from_melody(
            melody,
            BASE_DURATIONS,
            class_id=base_tune.class_,
            contour=base_tune.contour,
            terminal=base_tune.terminal,
            range_name=base_tune.range_,
            timing=base_tune.timing,
            gap_units=gap_units,
        )
        varied = vary_tune(candidate, profile, seed=rng.randint(0, 10**9))
        variants.append(_snap_tune_to_scale(varied, scale_notes))
    return variants


def _snap_tune_to_scale(tune: CharacteristicTune, scale_notes: Sequence[int]) -> CharacteristicTune:
    return CharacteristicTune(
        class_=tune.class_,
        contour=tune.contour,
        terminal=tune.terminal,
        range_=tune.range_,
        timing=tune.timing,
        anchor_points=[
            TuneAnchorPoint(
                pos=point.pos,
                upper_midi=scale_notes[_nearest_scale_index(point.upper_midi, scale_notes)],
            )
            for point in tune.anchor_points
        ],
        mood_cluster=tune.mood_cluster,
    )


def _scale_notes(min_midi: int, max_midi: int, pitch_classes: Sequence[int]) -> list[int]:
    normalized = {int(pc) % 12 for pc in pitch_classes}
    if not normalized:
        raise ValueError("scale_pitch_classes must not be empty")
    return [note for note in range(min_midi, max_midi + 1) if note % 12 in normalized]


def _nearest_scale_index(note: int, scale_notes: Sequence[int]) -> int:
    return min(range(len(scale_notes)), key=lambda idx: abs(scale_notes[idx] - note))


def _shift_scale(note: int, steps: int, scale_notes: Sequence[int]) -> int:
    idx = _nearest_scale_index(note, scale_notes)
    idx = max(0, min(len(scale_notes) - 1, idx + steps))
    return scale_notes[idx]


def _transpose_melody(melody: list[int], scale_notes: Sequence[int], rng: random.Random) -> list[int]:
    steps = rng.choice([-3, -2, -1, 0, 1, 2, 3])
    return [_shift_scale(note, steps, scale_notes) for note in melody]


def _shape_phrases(melody: list[int], scale_notes: Sequence[int], rng: random.Random) -> list[int]:
    shaped = list(melody)
    for start, end in PHRASE_SPANS:
        direction = rng.choice([-1, 1])
        for index in range(start, min(end, len(shaped))):
            phase = index - start
            if phase >= 2:
                shaped[index] = _shift_scale(shaped[index], direction, scale_notes)
    return shaped


def _decorate_repeats(melody: list[int], scale_notes: Sequence[int], rng: random.Random) -> list[int]:
    decorated = list(melody)
    for index in range(1, len(decorated)):
        if decorated[index] == decorated[index - 1] and rng.random() < 0.35:
            decorated[index] = _shift_scale(decorated[index], rng.choice([-1, 1]), scale_notes)
    return decorated


def _vary_cadences(melody: list[int], scale_notes: Sequence[int], rng: random.Random) -> list[int]:
    varied = list(melody)
    for cadence_index in [6, 12, 20, 25]:
        if cadence_index < len(varied):
            varied[cadence_index] = _shift_scale(varied[cadence_index], rng.choice([-2, -1, 1, 2]), scale_notes)
    return varied


def _clamp_and_limit_jumps(
    melody: list[int], scale_notes: Sequence[int], profile: TuneVariationProfile
) -> list[int]:
    limited = [max(profile.min_upper_midi, min(profile.max_upper_midi, melody[0]))]
    for note in melody[1:]:
        constrained = max(profile.min_upper_midi, min(profile.max_upper_midi, note))
        delta = constrained - limited[-1]
        if abs(delta) > profile.max_step_jump:
            constrained = _shift_scale(
                limited[-1],
                profile.max_step_jump if delta > 0 else -profile.max_step_jump,
                scale_notes,
            )
        limited.append(constrained)
    return limited
