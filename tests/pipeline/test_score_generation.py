from pathlib import Path
import json
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.core.romanization import parse_dialogue
from src.pipeline.score_generation import (
    ScoreGenerationOptions,
    generate_score_from_dialogue_text,
    generate_score_from_parsed_dialogue,
)
from src.schemas.score import FitherScoreV2Data

try:
    import yaml as _yaml  # noqa: F401
    HAS_YAML = True
except ModuleNotFoundError:
    HAS_YAML = False


def test_generate_score_from_dialogue_text():
    dialogue = "S1: q<′ k″ = ⟦.>⟧\nS2: < k<′ ⟦?0⟧"
    score = generate_score_from_dialogue_text(dialogue)

    assert score.format == "fither-score-v2"
    assert set(score.speakers.keys()) == {"S1", "S2"}
    assert len(score.chunks) == 2

    c1 = score.chunks[0]
    c2 = score.chunks[1]
    assert c1.speaker == "S1"
    assert c2.speaker == "S2"
    assert c2.start > c1.start
    assert c1.duration > 0
    assert score.speakers["S1"].characteristic_tune is not None
    assert score.speakers["S2"].characteristic_tune is not None


def test_generate_score_from_parsed_dialogue_and_validate():
    parsed = parse_dialogue("S1: k2<1>3 q4 = [[?+;]]")
    score = generate_score_from_parsed_dialogue(parsed)

    validated = FitherScoreV2Data.model_validate_json(score.to_schema().model_dump_json(by_alias=True))
    assert validated.format == score.format
    assert len(validated.chunks[0].upper_notes) == 5
    assert len(validated.chunks[0].lower_notes) >= 5
    assert validated.chunks[0].clacks[0].clack_type.value == "hard"


def test_generation_options_affect_timing():
    parsed = parse_dialogue("S1: k q <")
    options = ScoreGenerationOptions(
        syllable_duration_ticks=100,
        word_gap_ticks=20,
        utterance_gap_ticks=10,
    )
    score = generate_score_from_parsed_dialogue(parsed, options=options)
    first_chunk = score.chunks[0]
    expected_duration_seconds = (3 * 100 + 2 * 20) * 60.0 / (options.tempo_bpm * options.ticks_per_beat)
    assert first_chunk.duration == pytest.approx(expected_duration_seconds)


def test_sample_dialogue_parsing_and_score_generation_end_to_end():
    sample_path = Path(__file__).resolve().parents[2] / "examples" / "sample_dialogue.fir"
    dialogue_text = sample_path.read_text(encoding="utf-8")

    parsed = parse_dialogue(dialogue_text)
    score = generate_score_from_parsed_dialogue(parsed)

    assert len(parsed.lines) == 22
    assert set(score.speakers.keys()) == {"S1", "S2"}
    assert len(score.chunks) == len(parsed.lines)
    assert score.chunks[0].speaker == "S1"
    assert score.chunks[1].speaker == "S2"

    validated = FitherScoreV2Data.model_validate_json(score.to_schema().model_dump_json(by_alias=True))
    assert validated.format == "fither-score-v2"


def test_sample_dialogue_speaker_refs_resolve_with_source_path():
    sample_path = Path(__file__).resolve().parents[2] / "examples" / "sample_dialogue.fir"
    dialogue_text = sample_path.read_text(encoding="utf-8")

    parsed = parse_dialogue(dialogue_text, source_path=sample_path)
    score = generate_score_from_parsed_dialogue(parsed)

    assert score.speakers["S1"].name == "Older Adult"
    assert score.speakers["S2"].name == "Child"


def test_speaker_defaults_are_timbre_register_and_tune_distinct():
    score = generate_score_from_dialogue_text("S1: k\nS2: q")
    s1 = score.speakers["S1"]
    s2 = score.speakers["S2"]
    assert s1.instrument == "oboe"
    assert s2.instrument == "flute"
    assert (s2.base_register_midi or 0) - (s1.base_register_midi or 0) > 12
    assert s1.characteristic_tune != s2.characteristic_tune


def test_line_gaps_same_speaker_vs_speaker_change():
    dialogue = "S1: k\nS1: q\nS2: <"
    score = generate_score_from_dialogue_text(dialogue)
    c1, c2, c3 = score.chunks

    gap_same = c2.start - (c1.start + c1.duration)
    gap_change = c3.start - (c2.start + c2.duration)
    assert gap_change > gap_same


@pytest.mark.skipif(not HAS_YAML, reason="PyYAML not installed")
def test_directional_timing_profile_from_front_matter():
    dialogue = """---
speech_timing:
  slowly:
    syllable_duration_ticks: 240
    word_gap_ticks: 40
    line_gap_ticks: 120
---
S1 (slowly): k q
S1: k q
"""
    score = generate_score_from_dialogue_text(dialogue)
    c1, c2 = score.chunks
    default_options = ScoreGenerationOptions()
    sec_per_tick = 60.0 / (default_options.tempo_bpm * default_options.ticks_per_beat)

    assert c1.duration == pytest.approx((2 * 240 + 40) * sec_per_tick)
    assert c2.duration == pytest.approx((2 * 150 + 12) * sec_per_tick)
    assert c2.start == pytest.approx(c1.start + c1.duration + 120 * sec_per_tick)


@pytest.mark.skipif(not HAS_YAML, reason="PyYAML not installed")
def test_default_timing_profile_from_front_matter():
    dialogue = """---
speech_timing:
  default:
    syllable_duration_ticks: 300
    word_gap_ticks: 24
    line_gap_ticks: 180
    speaker_change_gap_ticks: 420
---
S1: k q
S2: k q
"""
    score = generate_score_from_dialogue_text(dialogue)
    c1, c2 = score.chunks
    default_options = ScoreGenerationOptions()
    sec_per_tick = 60.0 / (default_options.tempo_bpm * default_options.ticks_per_beat)

    assert c1.duration == pytest.approx((2 * 300 + 24) * sec_per_tick)
    assert c2.start == pytest.approx(c1.start + c1.duration + 420 * sec_per_tick)


def test_generator_can_emit_external_speaker_reference():
    options = ScoreGenerationOptions(
        speaker_output_mode="external_file",
        speaker_file_path="speakers/demo.json",
    )
    score = generate_score_from_dialogue_text("S1: k", options=options)
    assert score.speakers.type == "external_file"
    assert score.speakers.path == "speakers/demo.json"


def test_generator_can_load_per_speaker_definition_files(tmp_path):
    s1_path = tmp_path / "s1.json"
    s2_path = tmp_path / "s2.json"
    s1_path.write_text(
        json.dumps(
            {
                "id": "S1",
                "name": "Older Adult",
                "instrument": "oboe",
                "base_register_midi": 60,
                "characteristic_tune": {
                    "class": "ELDER",
                    "contour": "rise-fall",
                    "terminal": "fall",
                    "range": "wide",
                    "timing": "shaped",
                    "anchor_points": [
                        {"pos": 0.0, "upper_midi": 72},
                        {"pos": 0.5, "upper_midi": 79},
                        {"pos": 1.0, "upper_midi": 74},
                    ],
                    "mood_cluster": "[[.]]",
                },
            }
        ),
        encoding="utf-8",
    )
    s2_path.write_text(
        json.dumps(
            {
                "id": "S2",
                "name": "Child",
                "instrument": "flute",
                "base_register_midi": 76,
                "characteristic_tune": {
                    "class": "CHILD",
                    "contour": "rise-fall",
                    "terminal": "fall",
                    "range": "narrow",
                    "timing": "aligned",
                    "anchor_points": [
                        {"pos": 0.0, "upper_midi": 76},
                        {"pos": 0.5, "upper_midi": 83},
                        {"pos": 1.0, "upper_midi": 80},
                    ],
                    "mood_cluster": "[[?0]]",
                },
            }
        ),
        encoding="utf-8",
    )
    dialogue = f"""---
speakers:
  S1:
    path: {s1_path}
  S2:
    path: {s2_path}
---
S1: k
S2: q
"""

    score = generate_score_from_dialogue_text(dialogue)

    assert score.speakers["S1"].name == "Older Adult"
    assert score.speakers["S2"].name == "Child"
    assert score.speakers["S1"].characteristic_tune.anchor_points[-1].upper_midi == 74
    assert score.speakers["S2"].characteristic_tune.anchor_points[1].upper_midi == 83


def test_parse_dialogue_preserves_source_path_for_relative_speaker_imports(tmp_path):
    speakers_dir = tmp_path / "speakers"
    speakers_dir.mkdir()
    speaker_path = speakers_dir / "s1.json"
    speaker_path.write_text(
        json.dumps(
            {
                "id": "S1",
                "name": "Relative Speaker",
                "instrument": "oboe",
                "base_register_midi": 60,
            }
        ),
        encoding="utf-8",
    )

    dialogue_path = tmp_path / "nested" / "dialogue.fir"
    dialogue_path.parent.mkdir()
    dialogue_path.write_text(
        "---\n"
        "speakers:\n"
        "  S1:\n"
        "    path: ../speakers/s1.json\n"
        "---\n"
        "S1: k\n",
        encoding="utf-8",
    )

    parsed = parse_dialogue(dialogue_path.read_text(encoding="utf-8"), source_path=dialogue_path)
    score = generate_score_from_parsed_dialogue(parsed)

    assert parsed.source_path == str(dialogue_path)
    assert score.speakers["S1"].name == "Relative Speaker"
