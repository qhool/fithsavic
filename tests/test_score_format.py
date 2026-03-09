from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.score_format import (
    FORMAT_NAME,
    FitherScore,
    OnsetType,
    ScoreValidationError,
    SyllableContour,
    WidthClass,
    width_class_ratio,
)


def _minimal_score_dict():
    return {
        "format": "fither-score-v1",
        "global": {"tempo_bpm": 72, "ticks_per_beat": 480, "concert_a_hz": 440},
        "speakers": {
            "S1": {
                "id": "S1",
                "channel": 1,
                "instrument": "flute",
                "base_register_midi": 79,
                "whistle_timbre": {},
                "clack_timbre": {},
            }
        },
        "utterances": [],
    }


def test_parse_minimal_valid_score():
    score = FitherScore.from_dict(_minimal_score_dict())
    assert score.format == FORMAT_NAME
    assert "S1" in score.speakers
    assert score.utterances == []


def test_roundtrip_json():
    score = FitherScore.from_dict(_minimal_score_dict())
    encoded = score.to_json()
    decoded = FitherScore.from_json(encoded)
    assert decoded.to_dict() == score.to_dict()


def test_invalid_format_rejected():
    payload = _minimal_score_dict()
    payload["format"] = "wrong-format"
    with pytest.raises(ScoreValidationError):
        FitherScore.from_dict(payload)


def test_utterance_unknown_speaker_rejected():
    payload = _minimal_score_dict()
    payload["utterances"] = [
        {
            "id": "u1",
            "speaker": "S2",
            "start_tick": 0,
            "text": "=",
            "mood": "statement",
            "tune": {
                "class": "T1",
                "contour": "fall",
                "terminal": "high",
                "range": "wide",
                "timing": "late",
                "anchor_points": [{"pos": 0.0, "upper_midi": 80}],
                "mood_cluster": "⟦.⟧",
            },
            "words": [],
            "duration_ticks": 1,
        }
    ]
    with pytest.raises(ScoreValidationError):
        FitherScore.from_dict(payload)


def test_invalid_syllable_enum_rejected():
    payload = _minimal_score_dict()
    payload["utterances"] = [
        {
            "id": "u1",
            "speaker": "S1",
            "start_tick": 0,
            "text": "k",
            "mood": "statement",
            "tune": {
                "class": "T1",
                "contour": "fall",
                "terminal": "high",
                "range": "wide",
                "timing": "late",
                "anchor_points": [{"pos": 0.0, "upper_midi": 80}],
                "mood_cluster": "⟦.⟧",
            },
            "words": [
                {
                    "romanized": "k",
                    "syllables": [
                        {
                            "onset": "oops",
                            "contour": "parallel",
                            "width": 0,
                            "duration_ticks": 200,
                        }
                    ],
                }
            ],
            "duration_ticks": 200,
        }
    ]
    with pytest.raises(ScoreValidationError):
        FitherScore.from_dict(payload)


def test_width_ratio_helper_and_enums():
    assert width_class_ratio(WidthClass.PERFECT_FIFTH) == (3, 2)
    assert width_class_ratio(4) == (2, 1)
    assert OnsetType.SOFT.value == "soft"
    assert SyllableContour.DIVERGING.value == "diverging"

