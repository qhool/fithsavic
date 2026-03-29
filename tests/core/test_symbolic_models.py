import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.core.speech_models import Score, Signal, WidthClass, width_class_ratio, width_class_semitones
from src.schemas.score import FitherScoreV2Data


FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def test_symbolic_signal_piecewise_arithmetic_roundtrips():
    left = Signal.piecewise_constant([(0.0, 0.2), (0.5, 0.7)])
    right = Signal.constant(0.1)

    combined = left + (right * 2.0)
    schema_signal = combined.to_schema()

    assert schema_signal.is_piecewise
    assert schema_signal.segments[0].value == pytest.approx(0.4)
    assert schema_signal.segments[1].value == pytest.approx(0.9)


def test_symbolic_score_roundtrips_schema():
    score = FitherScoreV2Data.model_validate(_load_fixture("fither_score_v2_example.json"))

    runtime_score = Score.from_schema(score)
    roundtripped = runtime_score.to_schema()

    assert roundtripped.format == score.format
    assert roundtripped.speakers == score.speakers
    assert roundtripped.chunks[0].upper_notes == score.chunks[0].upper_notes
    assert roundtripped.chunks[0].metadata == score.chunks[0].metadata
    assert roundtripped.chunks[0].subtitles == score.chunks[0].subtitles
    assert roundtripped.chunks[0].expression[1].signal.evaluate(roundtripped.expression_context, t=0.2) == pytest.approx(
        score.chunks[0].expression[1].signal.evaluate(score.expression_context, t=0.2)
    )


def test_width_class_helpers_define_canonical_interval_semantics():
    assert width_class_semitones(WidthClass.UNISON) == 0
    assert width_class_semitones(WidthClass.MINOR_THIRD) == 3
    assert width_class_semitones(WidthClass.PERFECT_FOURTH) == 5
    assert width_class_semitones(WidthClass.PERFECT_FIFTH) == 7
    assert width_class_semitones(WidthClass.OCTAVE) == 12

    assert width_class_ratio(WidthClass.UNISON) == (1, 1)
    assert width_class_ratio(WidthClass.MINOR_THIRD) == (6, 5)
    assert width_class_ratio(WidthClass.PERFECT_FOURTH) == (4, 3)
    assert width_class_ratio(WidthClass.PERFECT_FIFTH) == (3, 2)
    assert width_class_ratio(WidthClass.OCTAVE) == (2, 1)
