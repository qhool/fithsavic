from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audio_renderer import _interpolate_upper_midi
from src.tune_variation import TuneVariationProfile
from src.melody_variants import (
    BASE_DURATIONS,
    BASE_MELODY,
    MelodyRenderOptions,
    base_melody_tune,
    build_melody_variant_score,
)


def test_base_melody_tune_matches_melody_length():
    tune = base_melody_tune()
    assert len(tune.anchor_points) >= len(BASE_MELODY)
    assert tune.anchor_points[0].pos == 0.0
    assert tune.anchor_points[-1].pos == 1.0


def test_base_melody_reconstructs_expected_notes_at_render_midpoints():
    profile = TuneVariationProfile()
    options = MelodyRenderOptions()
    score = build_melody_variant_score(profile, variant_count=1, seed=1, options=options)
    utterance = score.utterances[0]

    total_ticks = utterance.duration_ticks
    sampled = []
    cursor = utterance.start_tick
    for word_index, word in enumerate(utterance.words):
        syllable = word.syllables[0]
        midpoint = cursor + (syllable.duration_ticks // 2)
        rel_pos = (midpoint - utterance.start_tick) / total_ticks
        sampled.append(_interpolate_upper_midi(utterance, rel_pos))
        cursor += syllable.duration_ticks
        if word_index < len(utterance.words) - 1:
            cursor += options.note_gap_ticks

    assert sampled == BASE_MELODY


def test_build_melody_variant_score_creates_expected_utterances():
    profile = TuneVariationProfile(max_step_jump=4, max_anchor_shift=1, max_time_shift=0.03)
    score = build_melody_variant_score(profile, variant_count=3, seed=7)

    assert len(score.utterances) == 3
    assert all(utterance.speaker == "S1" for utterance in score.utterances)
    assert len(score.utterances[0].words) == len(BASE_DURATIONS)
    assert score.utterances[0].text == "Melody base"
    assert score.utterances[1].start_tick > score.utterances[0].start_tick
    assert score.utterances[2].start_tick > score.utterances[1].start_tick


def test_melody_variants_are_deterministic_for_seed():
    profile = TuneVariationProfile(max_step_jump=5)
    score_a = build_melody_variant_score(profile, variant_count=2, seed=123)
    score_b = build_melody_variant_score(profile, variant_count=2, seed=123)

    a_points = [point.to_dict() for point in score_a.utterances[1].tune.anchor_points]
    b_points = [point.to_dict() for point in score_b.utterances[1].tune.anchor_points]
    assert a_points == b_points


def test_melody_variant_differs_from_base_and_respects_jump_limit():
    profile = TuneVariationProfile(max_step_jump=4)
    score = build_melody_variant_score(profile, variant_count=2, seed=123)
    base = [point.upper_midi for point in score.utterances[0].tune.anchor_points]
    variant = [point.upper_midi for point in score.utterances[1].tune.anchor_points]

    assert variant != base
    for left, right in zip(variant, variant[1:]):
        assert abs(right - left) <= profile.max_step_jump


def test_custom_scale_pitch_classes_are_respected_in_variants():
    profile = TuneVariationProfile(max_step_jump=4)
    score = build_melody_variant_score(
        profile,
        variant_count=2,
        seed=321,
        options=MelodyRenderOptions(scale_pitch_classes=(0, 2, 3, 5, 7, 8, 10)),
    )
    allowed = {0, 2, 3, 5, 7, 8, 10}
    variant = [point.upper_midi for point in score.utterances[1].tune.anchor_points]
    assert all((pitch % 12) in allowed for pitch in variant)
