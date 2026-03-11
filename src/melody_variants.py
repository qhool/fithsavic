from __future__ import annotations

from dataclasses import dataclass
import random
from typing import List, Sequence

from src.score_format import (
    AnchorPoint,
    ClackTimbre,
    FitherScore,
    GlobalParams,
    OnsetType,
    Speaker,
    Syllable,
    SyllableContour,
    Tune,
    Utterance,
    WhistleTimbre,
    WidthClass,
    Word,
)
from src.tune_variation import TuneVariationProfile


BASE_MELODY: List[int] = [
    64, 62, 60, 62, 64, 64, 64,
    62, 62, 62, 64, 67, 67,
    64, 62, 60, 62, 64, 64, 64, 64,
    62, 62, 64, 62, 60,
]

BASE_DURATIONS: List[int] = [
    1, 1, 1, 1, 1, 1, 2,
    1, 1, 2, 1, 1, 2,
    1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 3,
]

PHRASE_SPANS = [(0, 7), (7, 13), (13, 21), (21, 26)]


@dataclass(frozen=True)
class MelodyRenderOptions:
    tempo_bpm: float = 96.0
    ticks_per_beat: int = 240
    note_gap_ticks: int = 12
    variant_gap_ticks: int = 240
    speaker_id: str = "S1"
    instrument: str = "oboe"
    base_register_midi: int = 72
    scale_pitch_classes: Sequence[int] = (0, 2, 4, 5, 7, 9, 11)


def base_melody_tune() -> Tune:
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
) -> Tune:
    if len(melody) != len(durations):
        raise ValueError("melody and durations must have the same length")
    if not melody:
        raise ValueError("melody must not be empty")

    total = sum(durations) + max(0, len(durations) - 1) * gap_units
    elapsed = 0.0
    points: List[AnchorPoint] = []
    edge = min(0.01, 0.25 / max(total, 1.0))
    for index, (note, duration) in enumerate(zip(melody, durations)):
        start = elapsed
        end = start + duration
        start_pos = max(0.0, min(1.0, start / total))
        hold_end_pos = max(start_pos, min(1.0, (end - edge) / total))
        if not points:
            points.append(AnchorPoint(pos=0.0, upper_midi=int(note)))
        else:
            boundary_pos = max(points[-1].pos + 1e-6, start_pos)
            points.append(AnchorPoint(pos=min(1.0, boundary_pos), upper_midi=int(note)))
        points.append(AnchorPoint(pos=hold_end_pos, upper_midi=int(note)))
        elapsed = end
        if index < len(durations) - 1:
            elapsed += gap_units

    points[-1] = AnchorPoint(pos=1.0, upper_midi=points[-1].upper_midi)

    return Tune(
        class_id=class_id,
        contour=contour,
        terminal=terminal,
        range=range_name,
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
) -> FitherScore:
    options = options or MelodyRenderOptions()
    note_gap_units = options.note_gap_ticks / options.ticks_per_beat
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
                profile,
                variant_count - 1,
                scale_pitch_classes=options.scale_pitch_classes,
                gap_units=note_gap_units,
                seed=seed,
            )
        )

    speaker = Speaker(
        id=options.speaker_id,
        name="MelodyVoice",
        channel=1,
        instrument=options.instrument,
        base_register_midi=options.base_register_midi,
        whistle_timbre=WhistleTimbre(attack_ms=35, release_ms=90, vibrato_cents=6, vibrato_hz=5.0),
        clack_timbre=ClackTimbre(instrument="woodblock", hard_midi=76, soft_midi=77, gain_db=-8),
    )

    utterances: List[Utterance] = []
    start_tick = 0
    for index, tune in enumerate(variants):
        words = _words_for_melody(
            ticks_per_beat=options.ticks_per_beat,
            note_gap_ticks=options.note_gap_ticks,
        )
        duration_ticks = sum(
            syllable.duration_ticks for word in words for syllable in word.syllables
        ) + max(0, len(words) - 1) * options.note_gap_ticks
        utterances.append(
            Utterance(
                id=f"melody_{index + 1}",
                speaker=options.speaker_id,
                start_tick=start_tick,
                text="Melody base" if index == 0 else f"Melody variant {index}",
                mood="demo",
                tune=tune,
                words=words,
                duration_ticks=duration_ticks,
            )
        )
        start_tick += duration_ticks + options.variant_gap_ticks

    return FitherScore(
        global_params=GlobalParams(
            tempo_bpm=options.tempo_bpm,
            ticks_per_beat=options.ticks_per_beat,
            concert_a_hz=440.0,
        ),
        speakers={options.speaker_id: speaker},
        utterances=utterances,
    )


def _words_for_melody(*, ticks_per_beat: int, note_gap_ticks: int) -> List[Word]:
    words: List[Word] = []
    for note_index, beats in enumerate(BASE_DURATIONS):
        syllable = Syllable(
            onset=OnsetType.NONE,
            contour=SyllableContour.PARALLEL,
            width=WidthClass.UNISON,
            duration_ticks=beats * ticks_per_beat,
            clack_offset_ticks=0,
            whistle_offset_ticks=0,
        )
        words.append(Word(romanized=f"n{note_index + 1}", syllables=[syllable]))
    return words


def _generate_melodic_variants(
    profile: TuneVariationProfile,
    count: int,
    *,
    scale_pitch_classes: Sequence[int],
    gap_units: float,
    seed: int | None = None,
) -> List[Tune]:
    rng = random.Random(seed)
    variants: List[Tune] = []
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
        variants.append(
            tune_from_melody(
                melody,
                BASE_DURATIONS,
                class_id="MARY",
                contour="level",
                terminal="low",
                range_name="narrow",
                timing="aligned",
                gap_units=gap_units,
            )
        )
    return variants


def _scale_notes(min_midi: int, max_midi: int, pitch_classes: Sequence[int]) -> List[int]:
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


def _transpose_melody(melody: List[int], scale_notes: Sequence[int], rng: random.Random) -> List[int]:
    shift = rng.choice([-1, 0, 1])
    if shift == 0:
        return melody
    return [_shift_scale(note, shift, scale_notes) for note in melody]


def _shape_phrases(melody: List[int], scale_notes: Sequence[int], rng: random.Random) -> List[int]:
    shaped = list(melody)
    for start, end in PHRASE_SPANS:
        if rng.random() < 0.35:
            continue
        direction = rng.choice([-1, 1])
        mid = (start + end - 1) / 2.0
        span = max(1.0, (end - start - 1) / 2.0)
        for idx in range(start + 1, end - 1):
            weight = max(0.0, 1.0 - abs(idx - mid) / span)
            steps = int(round(direction * weight))
            if steps != 0:
                shaped[idx] = _shift_scale(shaped[idx], steps, scale_notes)
    return shaped


def _decorate_repeats(melody: List[int], scale_notes: Sequence[int], rng: random.Random) -> List[int]:
    decorated = list(melody)
    run_start = 0
    while run_start < len(decorated):
        run_end = run_start + 1
        while run_end < len(decorated) and decorated[run_end] == decorated[run_start]:
            run_end += 1
        run_len = run_end - run_start
        if run_len >= 2 and rng.random() < 0.7:
            target = run_start + (run_len // 2)
            decorated[target] = _shift_scale(
                decorated[target],
                rng.choice([-1, 1]),
                scale_notes,
            )
        run_start = run_end
    return decorated


def _vary_cadences(melody: List[int], scale_notes: Sequence[int], rng: random.Random) -> List[int]:
    varied = list(melody)
    for _, end in PHRASE_SPANS:
        idx = end - 2
        if idx <= 0 or idx >= len(varied) - 1:
            continue
        if rng.random() < 0.6:
            varied[idx] = _shift_scale(varied[idx], rng.choice([-1, 1]), scale_notes)
    return varied


def _clamp_and_limit_jumps(
    melody: List[int], scale_notes: Sequence[int], profile: TuneVariationProfile
) -> List[int]:
    clamped: List[int] = []
    for note in melody:
        bounded = max(profile.min_upper_midi, min(profile.max_upper_midi, note))
        bounded = scale_notes[_nearest_scale_index(bounded, scale_notes)]
        if clamped:
            prev = clamped[-1]
            candidates = [
                candidate
                for candidate in scale_notes
                if profile.min_upper_midi <= candidate <= profile.max_upper_midi
                and abs(candidate - prev) <= profile.max_step_jump
            ]
            if candidates:
                bounded = min(candidates, key=lambda candidate: abs(candidate - bounded))
        clamped.append(bounded)
    return clamped
