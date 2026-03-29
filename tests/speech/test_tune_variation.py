from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.core.speech_models import CharacteristicTune
from src.speech.tune_variation import TuneVariationProfile, generate_tune_variants, vary_tune


def _make_tune(contour: str, points):
    return CharacteristicTune.model_validate(
        {
            "class": "T",
            "contour": contour,
            "terminal": "high",
            "range": "wide",
            "timing": "aligned",
            "anchor_points": points,
            "mood_cluster": "[[.]]",
        }
    )


def test_vary_tune_respects_max_step_jump_and_register_bounds():
    tune = _make_tune(
        "rise-fall",
        [
            {"pos": 0.0, "upper_midi": 72},
            {"pos": 0.45, "upper_midi": 84},
            {"pos": 1.0, "upper_midi": 76},
        ],
    )
    profile = TuneVariationProfile(
        min_upper_midi=70,
        max_upper_midi=86,
        max_step_jump=4,
        max_anchor_shift=2,
        max_time_shift=0.05,
        range_scale_min=0.95,
        range_scale_max=1.05,
    )

    varied = vary_tune(tune, profile, seed=1234)
    mids = [point.upper_midi for point in varied.anchor_points]

    assert all(profile.min_upper_midi <= midi <= profile.max_upper_midi for midi in mids)
    for left, right in zip(mids, mids[1:]):
        assert abs(right - left) <= profile.max_step_jump


def test_vary_tune_preserves_rise_direction():
    tune = _make_tune(
        "rise",
        [
            {"pos": 0.0, "upper_midi": 70},
            {"pos": 1.0, "upper_midi": 78},
        ],
    )
    profile = TuneVariationProfile(max_step_jump=6, max_anchor_shift=2)
    varied = vary_tune(tune, profile, seed=5)
    assert varied.anchor_points[-1].upper_midi > varied.anchor_points[0].upper_midi


def test_generate_tune_variants_count_and_sorting():
    tune = _make_tune(
        "fall",
        [
            {"pos": 0.0, "upper_midi": 82},
            {"pos": 0.5, "upper_midi": 79},
            {"pos": 1.0, "upper_midi": 74},
        ],
    )
    profile = TuneVariationProfile(max_time_shift=0.04)
    variants = generate_tune_variants(tune, profile, count=4, seed=42)

    assert len(variants) == 4
    for variant in variants:
        positions = [point.pos for point in variant.anchor_points]
        assert positions == sorted(positions)
        assert positions[0] == 0.0
        assert positions[-1] == 1.0
        assert variant.anchor_points[-1].upper_midi < variant.anchor_points[0].upper_midi
