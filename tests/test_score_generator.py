from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.romanization_parser import parse_dialogue
from src.score_format import FitherScore
from src.score_generator import (
    ScoreGenerationOptions,
    generate_score_from_dialogue_text,
    generate_score_from_parsed_dialogue,
)

try:
    import yaml as _yaml  # noqa: F401
    HAS_YAML = True
except ModuleNotFoundError:
    HAS_YAML = False


def test_generate_score_from_dialogue_text():
    dialogue = "S1: q<′ k″ = ⟦.>⟧\nS2: < k<′ ⟦?0⟧"
    score = generate_score_from_dialogue_text(dialogue)

    assert score.format == "fither-score-v1"
    assert set(score.speakers.keys()) == {"S1", "S2"}
    assert len(score.utterances) == 2

    u1 = score.utterances[0]
    u2 = score.utterances[1]
    assert u1.speaker == "S1"
    assert u2.speaker == "S2"
    assert u1.tune.class_id == "T4"
    assert u2.tune.class_id == "T5"
    assert u2.start_tick > u1.start_tick
    assert u1.duration_ticks > 0


def test_generate_score_from_parsed_dialogue_and_validate():
    parsed = parse_dialogue("S1: k2<1>3 q4 = [[?+;]]")
    score = generate_score_from_parsed_dialogue(parsed)

    # Validate generated object against strict score parser.
    validated = FitherScore.from_dict(score.to_dict())
    assert validated.format == score.format
    assert validated.utterances[0].words[0].syllables[0].width == 2
    assert validated.utterances[0].words[1].syllables[0].onset.value == "soft"


def test_generation_options_affect_timing():
    parsed = parse_dialogue("S1: k q <")
    options = ScoreGenerationOptions(
        syllable_duration_ticks=100,
        word_gap_ticks=20,
        utterance_gap_ticks=10,
    )
    score = generate_score_from_parsed_dialogue(parsed, options=options)
    assert score.utterances[0].duration_ticks == 340


def test_sample_dialogue_parsing_and_score_generation_end_to_end():
    sample_path = Path(__file__).resolve().parents[1] / "examples" / "sample_dialogue.fir"
    dialogue_text = sample_path.read_text(encoding="utf-8")

    parsed = parse_dialogue(dialogue_text)
    score = generate_score_from_parsed_dialogue(parsed)

    assert len(parsed["lines"]) == 22
    assert set(score.speakers.keys()) == {"S1", "S2"}
    assert len(score.utterances) == len(parsed["lines"])
    assert score.utterances[0].speaker == "S1"
    assert score.utterances[1].speaker == "S2"

    validated = FitherScore.from_dict(score.to_dict())
    assert validated.format == "fither-score-v1"


def test_speaker_defaults_are_timbre_and_register_distinct():
    score = generate_score_from_dialogue_text("S1: k\nS2: q")
    s1 = score.speakers["S1"]
    s2 = score.speakers["S2"]
    assert s1.instrument == "oboe"
    assert s2.instrument == "flute"
    assert s2.base_register_midi - s1.base_register_midi > 12


def test_line_gaps_same_speaker_vs_speaker_change():
    dialogue = "S1: k\nS1: q\nS2: <"
    score = generate_score_from_dialogue_text(dialogue)
    u1, u2, u3 = score.utterances

    gap_same = u2.start_tick - (u1.start_tick + u1.duration_ticks)
    gap_change = u3.start_tick - (u2.start_tick + u2.duration_ticks)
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
    u1, u2 = score.utterances

    # u1: 2 syllables * 240 + 1 gap * 40
    assert u1.duration_ticks == 520
    # u2 uses defaults (150, 12): 2*150 + 12
    assert u2.duration_ticks == 312

    # Start of second line should include custom line gap from first line profile.
    assert u2.start_tick == u1.start_tick + u1.duration_ticks + 120
