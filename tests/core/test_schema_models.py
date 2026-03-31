import copy
import json
from pathlib import Path
import sys

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.core.speech_models import cluster_specs_from_data, load_score_file, load_vocal_motor_file
from src.schemas.score import FitherScoreV2Data
from src.schemas.vocal_motor import VocalMotorControlData
from src.schemas.writing import ClusterSpecDocumentData


FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def test_score_v2_fixture_validates_and_roundtrips():
    payload = _load_fixture("fither_score_v2_example.json")

    score = FitherScoreV2Data.model_validate(payload)
    decoded = FitherScoreV2Data.model_validate_json(score.model_dump_json(by_alias=True))

    assert decoded.format == score.format
    assert decoded.global_.scale == score.global_.scale
    assert decoded.expression_context == score.expression_context
    assert decoded.speakers == score.speakers
    assert decoded.chunks == score.chunks
    assert decoded.model_dump(mode="json", by_alias=True)["format"] == payload["format"]
    assert decoded.chunks[0].expression[0].signal.segments[1].start == pytest.approx(0.05)
    assert decoded.expression_context.constants["brightness_slope"] == pytest.approx(0.225)
    assert decoded.expression_context.signals["color_base"].evaluate(decoded.expression_context, t=0.0) == pytest.approx(0.4)
    assert decoded.speakers["S1"].characteristic_tune.anchor_points[-1].upper_midi == 67
    assert decoded.speakers["S1"].pitch_mapping.shared_tension.degree_scale == pytest.approx(0.055)
    assert decoded.speakers["S1"].source_control_mapping.shared.medial_adduction.offset == pytest.approx(0.72)
    assert decoded.speakers["S1"].clack_profile.hard.speed_scale == pytest.approx(1.3)
    assert decoded.chunks[0].metadata.tags == ["generated_from_score", "declarative"]
    assert decoded.chunks[0].provenance.source_chunk_id == "dialogue-line-0"


def test_score_v2_speaker_accepts_acoustic_profile():
    payload = _load_fixture("fither_score_v2_example.json")
    payload["speakers"]["S1"]["acoustic_profile"] = {
        "tract_length_scale": 1.18,
        "wave_speed_scale": 0.97,
        "damping_scale": 0.88,
        "source_gain_db": 4.0,
        "source_position_ratio": 0.07,
        "readout_position_ratio": 0.96,
        "amplifier_organ": {
            "resonance_hz": 620.0,
            "bandwidth_hz": 150.0,
            "gain_db": 5.0,
            "mix": 0.55,
        },
    }

    score = FitherScoreV2Data.model_validate(payload)
    acoustic = score.speakers["S1"].acoustic_profile

    assert acoustic is not None
    assert acoustic.tract_length_scale == pytest.approx(1.18)
    assert acoustic.wave_speed_scale == pytest.approx(0.97)
    assert acoustic.source_gain_db == pytest.approx(4.0)
    assert acoustic.readout_position_ratio == pytest.approx(0.96)
    assert acoustic.amplifier_organ is not None
    assert acoustic.amplifier_organ.resonance_hz == pytest.approx(620.0)
    assert acoustic.amplifier_organ.mix == pytest.approx(0.55)


def test_score_v2_rejects_unknown_speaker():
    payload = copy.deepcopy(_load_fixture("fither_score_v2_example.json"))
    payload["chunks"][0]["speaker"] = "S9"

    with pytest.raises(ValidationError):
        FitherScoreV2Data.model_validate(payload)


def test_score_v2_rejects_expression_signal_past_chunk_end():
    payload = copy.deepcopy(_load_fixture("fither_score_v2_example.json"))
    payload["chunks"][0]["expression"][0]["signal"].append([1.3, 0.0])

    with pytest.raises(ValidationError):
        FitherScoreV2Data.model_validate(payload)


def test_score_v2_accepts_overlapping_chunks_for_different_speakers():
    payload = copy.deepcopy(_load_fixture("fither_score_v2_example.json"))
    overlapping_chunk = copy.deepcopy(payload["chunks"][0])
    overlapping_chunk["id"] = "c2"
    overlapping_chunk["speaker"] = "S2"
    overlapping_chunk["start"] = 0.6
    payload["chunks"].append(overlapping_chunk)

    score = FitherScoreV2Data.model_validate(payload)

    assert len(score.chunks) == 2


def test_score_v2_rejects_overlapping_chunks_for_same_speaker():
    payload = copy.deepcopy(_load_fixture("fither_score_v2_example.json"))
    overlapping_chunk = copy.deepcopy(payload["chunks"][0])
    overlapping_chunk["id"] = "c2"
    overlapping_chunk["speaker"] = "S1"
    overlapping_chunk["start"] = 0.6
    payload["chunks"].append(overlapping_chunk)

    with pytest.raises(ValidationError):
        FitherScoreV2Data.model_validate(payload)


def test_vocal_motor_fixture_validates_and_roundtrips():
    payload = _load_fixture("vocal_motor_control_example.json")

    control = VocalMotorControlData.model_validate(payload)
    decoded = VocalMotorControlData.model_validate_json(control.model_dump_json())

    assert decoded == control
    assert decoded.speakers == control.speakers
    assert decoded.expression_context == control.expression_context
    assert decoded.expression_context.functions["osc"].args == ["t", "freq"]
    assert decoded.expression_context.signals["jaw_modulator"].evaluate(decoded.expression_context, t=0.0) == pytest.approx(0.0)
    assert decoded.chunks[0].channels.jaw.clacks[0].closure_drive == pytest.approx(0.95)
    assert decoded.model_dump(mode="json")["format"] == payload["format"]
    assert decoded.speakers["S1"].pitch_mapping.shared_tension.octave_scale == pytest.approx(0.1)
    assert decoded.speakers["S1"].source_control_mapping.shared.lateral_abduction.offset == pytest.approx(0.2)
    assert decoded.speakers["S1"].clack_profile.soft.contact_width_ms == pytest.approx(11.5)
    assert decoded.chunks[0].metadata.tags == ["translated_from_score"]
    assert decoded.chunks[0].provenance.stage == "score_to_vocal_motor"
    assert decoded.chunks[0].subtitles[0].blocks[0].name == "romanization"


def test_vocal_motor_rejects_unsorted_piecewise_signal():
    payload = copy.deepcopy(_load_fixture("vocal_motor_control_example.json"))
    payload["chunks"][0]["channels"]["jaw"]["position"] = [
        [0.2, "0.30 + 0.08*sin(2*pi*1.5*t)"],
        [0.0, 0.3],
    ]

    with pytest.raises(ValidationError):
        VocalMotorControlData.model_validate(payload)


def test_vocal_motor_rejects_subtitle_block_past_chunk_end():
    payload = copy.deepcopy(_load_fixture("vocal_motor_control_example.json"))
    payload["chunks"][0]["subtitles"][0]["end"] = 0.9

    with pytest.raises(ValidationError):
        VocalMotorControlData.model_validate(payload)


def test_vocal_motor_accepts_overlapping_chunks_for_different_speakers():
    payload = copy.deepcopy(_load_fixture("vocal_motor_control_example.json"))
    payload["speakers"]["S2"] = {"id": "S2", "name": "Child"}
    overlapping_chunk = copy.deepcopy(payload["chunks"][0])
    overlapping_chunk["id"] = "vm2"
    overlapping_chunk["speaker"] = "S2"
    overlapping_chunk["start"] = 0.2
    payload["chunks"].append(overlapping_chunk)

    control = VocalMotorControlData.model_validate(payload)

    assert len(control.chunks) == 2


def test_vocal_motor_rejects_overlapping_chunks_for_same_speaker():
    payload = copy.deepcopy(_load_fixture("vocal_motor_control_example.json"))
    overlapping_chunk = copy.deepcopy(payload["chunks"][0])
    overlapping_chunk["id"] = "vm2"
    overlapping_chunk["speaker"] = "S1"
    overlapping_chunk["start"] = 0.2
    payload["chunks"].append(overlapping_chunk)

    with pytest.raises(ValidationError):
        VocalMotorControlData.model_validate(payload)


def test_score_v2_accepts_external_speaker_reference():
    payload = copy.deepcopy(_load_fixture("fither_score_v2_example.json"))
    payload["speakers"] = {
        "type": "external_file",
        "path": "tests/fixtures/shared_speakers.json",
    }
    payload["chunks"][0]["speaker"] = "S9"

    score = FitherScoreV2Data.model_validate(payload)

    assert score.speakers.path == "tests/fixtures/shared_speakers.json"


def test_vocal_motor_accepts_external_speaker_reference():
    payload = copy.deepcopy(_load_fixture("vocal_motor_control_example.json"))
    payload["speakers"] = {
        "type": "external_file",
        "path": "tests/fixtures/shared_speakers.json",
    }
    payload["chunks"][0]["speaker"] = "S9"

    control = VocalMotorControlData.model_validate(payload)

    assert control.speakers.path == "tests/fixtures/shared_speakers.json"


def test_writing_schema_accepts_cluster_documents_with_legacy_length_class():
    payload = {
        "clusters": [
            {
                "id": "C1",
                "radials": [
                    {
                        "onset": "soft",
                        "curvature": "cw",
                        "lengthClass": 3,
                    }
                ],
            }
        ]
    }

    document = ClusterSpecDocumentData.model_validate(payload)
    clusters = cluster_specs_from_data(payload)

    assert document.root[0].id == "C1"
    assert clusters[0].radials[0].separation_indicator == 2


def test_writing_schema_rejects_radial_without_indicator_or_length_class():
    payload = [
        {
            "id": "C1",
            "radials": [
                {
                    "onset": "soft",
                    "curvature": "cw",
                }
            ],
        }
    ]

    with pytest.raises(ValidationError):
        ClusterSpecDocumentData.model_validate(payload)


def test_load_score_file_resolves_external_speaker_reference(tmp_path: Path):
    speakers_path = tmp_path / "shared_speakers.json"
    speakers_path.write_text(
        json.dumps(
            {
                "S1": {
                    "id": "S1",
                    "name": "Resolved Speaker",
                    "channel": 1,
                    "base_register_midi": 64,
                }
            }
        ),
        encoding="utf-8",
    )

    payload = copy.deepcopy(_load_fixture("fither_score_v2_example.json"))
    payload["speakers"] = {"type": "external_file", "path": speakers_path.name}
    score_path = tmp_path / "example.score.json"
    score_path.write_text(json.dumps(payload), encoding="utf-8")

    score = load_score_file(score_path)

    assert isinstance(score.speakers, dict)
    assert score.speakers["S1"].name == "Resolved Speaker"


def test_load_vocal_motor_file_resolves_external_speaker_reference(tmp_path: Path):
    speakers_path = tmp_path / "shared_speakers.json"
    speakers_path.write_text(
        json.dumps(
            {
                "S1": {
                    "id": "S1",
                    "name": "Resolved Speaker",
                    "channel": 1,
                    "base_register_midi": 64,
                }
            }
        ),
        encoding="utf-8",
    )

    payload = copy.deepcopy(_load_fixture("vocal_motor_control_example.json"))
    payload["speakers"] = {"type": "external_file", "path": speakers_path.name}
    control_path = tmp_path / "example.vocal_motor.json"
    control_path.write_text(json.dumps(payload), encoding="utf-8")

    control = load_vocal_motor_file(control_path)

    assert isinstance(control.speakers, dict)
    assert control.speakers["S1"].name == "Resolved Speaker"
