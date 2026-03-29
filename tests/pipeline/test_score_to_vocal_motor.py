import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.core.speech_models import ExpressionChannel, Score
from src.pipeline.score_to_vocal_motor import MatrixSignalTransform, TransformState, translate_score_to_vocal_motor
from src.schemas.score import FitherScoreV2Data
from src.schemas.vocal_motor import VocalMotorControlData


FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def test_translate_score_fixture_to_vocal_motor_and_validate():
    score = Score.from_schema(FitherScoreV2Data.model_validate(_load_fixture("fither_score_v2_example.json")))

    control = translate_score_to_vocal_motor(score)
    validated = VocalMotorControlData.model_validate_json(control.to_schema().model_dump_json())

    assert validated.format == "fither-vocal-motor-control-v1"
    assert len(validated.chunks) == len(score.chunks)
    assert validated.speakers == score.to_schema().speakers
    assert validated.chunks[0].subtitles == score.chunks[0].subtitles
    assert "generated_from_score" in validated.chunks[0].metadata.tags
    assert "translated_from_score" in validated.chunks[0].metadata.tags
    assert validated.chunks[0].provenance.source_chunk_id == score.chunks[0].id
    assert validated.chunks[0].provenance.stage == "score_to_vocal_motor"


def test_translate_score_to_vocal_motor_maps_relative_pitch_to_tension():
    score = Score.from_schema(FitherScoreV2Data.model_validate(_load_fixture("fither_score_v2_example.json")))

    control = translate_score_to_vocal_motor(score)
    chunk = control.chunks[0]

    left_tension = chunk.channels.syrinx_left.labial_tension.evaluate(control.expression_context, t=0.04)
    right_tension = chunk.channels.syrinx_right.labial_tension.evaluate(control.expression_context, t=0.04)

    assert left_tension == pytest.approx(0.72, abs=1e-3)
    assert right_tension == pytest.approx(0.665, abs=1e-3)


def test_translate_score_to_vocal_motor_adds_chunk_expression_signals():
    score = Score.from_schema(FitherScoreV2Data.model_validate(_load_fixture("fither_score_v2_example.json")))

    control = translate_score_to_vocal_motor(score)

    assert "chunk_c1_expr_volume" in control.expression_context.signals
    assert "chunk_c1_expr_color" in control.expression_context.signals
    air = control.chunks[0].channels.respiration.air_sac_pressure_drive.evaluate(
        control.expression_context,
        t=0.1,
    )
    assert 0.0 <= air <= 1.0


def test_translate_score_with_external_speaker_reference_preserves_reference():
    payload = copy.deepcopy(_load_fixture("fither_score_v2_example.json"))
    payload["speakers"] = {
        "type": "external_file",
        "path": "tests/fixtures/shared_speakers.json",
    }
    score = Score.from_schema(FitherScoreV2Data.model_validate(payload))

    control = translate_score_to_vocal_motor(score)

    assert control.speakers.type == "external_file"
    assert control.speakers.path == "tests/fixtures/shared_speakers.json"


def test_matrix_signal_transform_drops_zero_coefficient_terms():
    score = Score.from_schema(FitherScoreV2Data.model_validate(_load_fixture("fither_score_v2_example.json")))
    chunk = score.chunks[0]
    transform = MatrixSignalTransform(
        target="demo",
        input_order=("bias", "volume", "brightness"),
        output_order=("demo_signal",),
        coefficients=((0.5, 1.0, 0.0),),
    )

    state = TransformState(
        chunk=chunk,
        speaker=score.speakers[chunk.speaker],
        context=score.expression_context,
        expression_refs={
            ExpressionChannel.VOLUME: chunk.expression[0].signal.copy(),
            ExpressionChannel.BRIGHTNESS: chunk.expression[1].signal.copy(),
        },
        note_refs={},
    )

    output = transform.apply(state)["demo_signal"].to_schema()

    assert "brightness" not in str(output.root)
