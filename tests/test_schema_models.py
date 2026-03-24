import copy
import json
from pathlib import Path
import sys

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.schemas.score import FitherScoreV2
from src.schemas.vocal_motor import VocalMotorControl


FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def test_score_v2_fixture_validates_and_roundtrips():
    payload = _load_fixture("fither_score_v2_example.json")

    score = FitherScoreV2.model_validate(payload)
    decoded = FitherScoreV2.model_validate_json(score.model_dump_json(by_alias=True))

    assert decoded.format == score.format
    assert decoded.global_.scale == score.global_.scale
    assert decoded.expression_context == score.expression_context
    assert decoded.speakers == score.speakers
    assert decoded.chunks == score.chunks
    assert decoded.model_dump(mode="json", by_alias=True)["format"] == payload["format"]
    assert decoded.chunks[0].expression[0].signal[1][0] == pytest.approx(0.05)
    assert decoded.expression_context.constants["brightness_slope"] == pytest.approx(0.225)


def test_score_v2_rejects_unknown_speaker():
    payload = copy.deepcopy(_load_fixture("fither_score_v2_example.json"))
    payload["chunks"][0]["speaker"] = "S9"

    with pytest.raises(ValidationError):
        FitherScoreV2.model_validate(payload)


def test_score_v2_rejects_expression_signal_past_chunk_end():
    payload = copy.deepcopy(_load_fixture("fither_score_v2_example.json"))
    payload["chunks"][0]["expression"][0]["signal"].append([1.3, 0.0])

    with pytest.raises(ValidationError):
        FitherScoreV2.model_validate(payload)


def test_vocal_motor_fixture_validates_and_roundtrips():
    payload = _load_fixture("vocal_motor_control_example.json")

    control = VocalMotorControl.model_validate(payload)
    decoded = VocalMotorControl.model_validate_json(control.model_dump_json())

    assert decoded == control
    assert decoded.speakers == control.speakers
    assert decoded.expression_context.functions["osc"].args == ["t", "freq"]
    assert decoded.channels.jaw.clacks[0].closure_drive == pytest.approx(0.95)
    assert decoded.model_dump(mode="json")["format"] == payload["format"]


def test_vocal_motor_rejects_unsorted_piecewise_signal():
    payload = copy.deepcopy(_load_fixture("vocal_motor_control_example.json"))
    payload["channels"]["jaw"]["position"] = [
        [0.2, "0.30 + 0.08*sin(2*pi*1.5*t)"],
        [0.0, 0.3],
    ]

    with pytest.raises(ValidationError):
        VocalMotorControl.model_validate(payload)


def test_score_v2_accepts_external_speaker_reference():
    payload = copy.deepcopy(_load_fixture("fither_score_v2_example.json"))
    payload["speakers"] = {
        "type": "external_file",
        "path": "tests/fixtures/shared_speakers.json",
    }
    payload["chunks"][0]["speaker"] = "S9"

    score = FitherScoreV2.model_validate(payload)

    assert score.speakers.path == "tests/fixtures/shared_speakers.json"


def test_vocal_motor_accepts_external_speaker_reference():
    payload = copy.deepcopy(_load_fixture("vocal_motor_control_example.json"))
    payload["speakers"] = {
        "type": "external_file",
        "path": "tests/fixtures/shared_speakers.json",
    }

    control = VocalMotorControl.model_validate(payload)

    assert control.speakers.path == "tests/fixtures/shared_speakers.json"
