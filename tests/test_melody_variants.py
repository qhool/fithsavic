from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.tune_variation import TuneVariationProfile
from src.melody_variants import (
    BASE_DURATIONS,
    BASE_MELODY,
    MelodyRenderOptions,
    base_melody_tune,
    build_melody_variant_score,
    interpolate_tune_midi,
)


def test_base_melody_tune_matches_melody_length():
    tune = base_melody_tune()
    assert len(tune.anchor_points) >= len(BASE_MELODY)
    assert tune.anchor_points[0].pos == 0.0
    assert tune.anchor_points[-1].pos == 1.0


def test_base_melody_reconstructs_expected_notes_at_render_midpoints():
    tune = base_melody_tune()
    options = MelodyRenderOptions()
    total_ticks = sum(beat * options.ticks_per_beat for beat in BASE_DURATIONS) + max(
        0, len(BASE_DURATIONS) - 1
    ) * options.note_gap_ticks

    sampled = []
    cursor = 0
    for index, beats in enumerate(BASE_DURATIONS):
        duration_ticks = beats * options.ticks_per_beat
        midpoint = cursor + (duration_ticks / 2)
        rel_pos = midpoint / total_ticks
        sampled.append(interpolate_tune_midi(tune, rel_pos))
        cursor += duration_ticks
        if index < len(BASE_DURATIONS) - 1:
            cursor += options.note_gap_ticks

    assert sampled == BASE_MELODY


def test_build_melody_variant_score_creates_expected_chunks():
    profile = TuneVariationProfile(max_step_jump=4, max_anchor_shift=1, max_time_shift=0.03)
    score = build_melody_variant_score(profile, variant_count=3, seed=7)

    assert len(score.chunks) == 3
    assert all(chunk.speaker == "S1" for chunk in score.chunks)
    assert len(score.chunks[0].upper_notes) == len(BASE_DURATIONS)
    assert all(not chunk.lower_notes for chunk in score.chunks)
    assert score.chunks[1].start > score.chunks[0].start
    assert score.chunks[2].start > score.chunks[1].start
    assert score.speakers["S1"].characteristic_tune is not None


def test_melody_variants_are_deterministic_for_seed():
    profile = TuneVariationProfile(max_step_jump=5)
    score_a = build_melody_variant_score(profile, variant_count=2, seed=123)
    score_b = build_melody_variant_score(profile, variant_count=2, seed=123)

    a_degrees = [note.pitch.degree for note in score_a.chunks[1].upper_notes]
    b_degrees = [note.pitch.degree for note in score_b.chunks[1].upper_notes]
    assert a_degrees == b_degrees


def test_melody_variant_differs_from_base_and_respects_jump_limit():
    profile = TuneVariationProfile(max_step_jump=4)
    score = build_melody_variant_score(profile, variant_count=2, seed=123)
    base = [note.pitch.degree for note in score.chunks[0].upper_notes]
    variant = [note.pitch.degree for note in score.chunks[1].upper_notes]

    assert variant != base
    for left, right in zip(variant, variant[1:]):
        assert abs(right - left) <= profile.max_step_jump


def test_custom_scale_pitch_classes_are_respected_in_variants():
    profile = TuneVariationProfile(max_step_jump=4)
    options = MelodyRenderOptions(scale_pitch_classes=(0, 2, 3, 5, 7, 8, 10))
    score = build_melody_variant_score(profile, variant_count=2, seed=321, options=options)
    base_register = score.speakers["S1"].base_register_midi or options.base_register_midi
    allowed = {0, 2, 3, 5, 7, 8, 10}
    variant = [base_register + note.pitch.degree for note in score.chunks[1].upper_notes]
    assert all((pitch % 12) in allowed for pitch in variant)
