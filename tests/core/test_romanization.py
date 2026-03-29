from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    import yaml as _yaml  # noqa: F401
    HAS_YAML = True
except ModuleNotFoundError:
    HAS_YAML = False

from src.core.romanization import (
    Dialogue,
    RomanizedText,
    parse_dialogue,
    parse_dialogue_line,
    parse_mood_cluster,
    parse_romanization,
    parse_romanized_word,
)


def test_parse_unicode_word_example():
    word = parse_romanized_word("k″<′>‴")
    assert len(word.syllables) == 3

    s1, s2, s3 = word.syllables
    assert s1.onset == "hard"
    assert s1.contour == "parallel"
    assert s1.width_level == 2

    assert s2.onset == "none"
    assert s2.contour == "converging"
    assert s2.width_level == 1

    assert s3.onset == "none"
    assert s3.contour == "diverging"
    assert s3.width_level == 3


def test_parse_ascii_word_example():
    word = parse_romanized_word("k''<'>'''")
    assert [s.raw for s in word.syllables] == ["k''", "<'", ">'''"]
    assert [s.width_level for s in word.syllables] == [2, 1, 3]


def test_parse_numeric_word_example():
    word = parse_romanized_word("k2<1>3")
    assert [s.width_level for s in word.syllables] == [2, 1, 3]


def test_parse_placeholder_syllable():
    word = parse_romanized_word("=")
    assert len(word.syllables) == 1
    assert word.syllables[0].explicit_parallel is True
    assert word.syllables[0].width_level == 0


def test_parse_sentence_with_unicode_mood_cluster():
    ast = parse_romanization("k″<′>‴ q⁗ = ⟦?+;⟧")
    assert len(ast.words) == 3
    assert ast.mood is not None
    assert ast.mood.act == "?"
    assert ast.mood.bias == "+"
    assert ast.mood.discourse == ";"
    assert ast.mood.bracket_style == "unicode"


def test_parse_sentence_with_ascii_mood_cluster():
    ast = parse_romanization("k2<1>3 q4 = [[?-:]]")
    assert len(ast.words) == 3
    assert ast.mood is not None
    assert ast.mood.act == "?"
    assert ast.mood.bias == "-"
    assert ast.mood.discourse == ":"
    assert ast.mood.bracket_style == "ascii"


def test_parse_mood_cluster_evaluative_ascii():
    mood = parse_mood_cluster("!!+^*", bracket_style="ascii")
    assert mood.act == "evaluative"
    assert mood.bias == "+"
    assert mood.force == "^"
    assert mood.discourse == "*"


def test_parse_mood_cluster_allows_multiple_knowledge_markers():
    mood = parse_mood_cluster('.">', bracket_style="ascii")
    assert mood.act == "."
    assert mood.knowledge == '">'


def test_romanization_model_roundtrips_text():
    text = "k2<1>3 q4 = [[?-:]]"
    parsed = parse_romanization(text)

    assert parsed.to_text() == text

    rebuilt = RomanizedText.from_schema(parsed.to_schema())
    assert rebuilt.to_text() == text


def test_reject_bad_symbol():
    with pytest.raises(ValueError):
        parse_romanized_word("x")


def test_parse_dialogue_line_with_speaker():
    parsed = parse_dialogue_line("S1: q<′ k″ = ⟦.>⟧")
    assert parsed.to_schema().type == "dialogueLine"
    assert parsed.speaker == "S1"
    assert parsed.direction is None
    assert len(parsed.utterance.words) == 3
    assert parsed.utterance.mood is not None
    assert parsed.utterance.mood.raw == ".>"


def test_parse_dialogue_multiline():
    text = "S1: q<′ k″ = ⟦.>⟧\nS2: < k<′ ⟦?0⟧"
    parsed = parse_dialogue(text)
    assert parsed.to_schema().type == "dialogue"
    assert len(parsed.lines) == 2
    assert parsed.lines[0].speaker == "S1"
    assert parsed.lines[1].speaker == "S2"
    assert parsed.lines[1].utterance.mood is not None
    assert parsed.lines[1].utterance.mood.raw == "?0"


def test_dialogue_model_roundtrips_text_and_source_path():
    text = "S1: q<′ k″ = ⟦.>⟧\nS2: < k<′ ⟦?0⟧"
    parsed = parse_dialogue(text, source_path="examples/sample_dialogue.fir")

    assert parsed.to_text() == text
    assert parsed.source_path == "examples/sample_dialogue.fir"

    rebuilt = Dialogue.from_schema(parsed.to_schema())
    assert rebuilt.to_text() == text
    assert rebuilt.source_path == "examples/sample_dialogue.fir"


def test_parse_dialogue_line_rejects_invalid_speaker_id():
    with pytest.raises(ValueError):
        parse_dialogue_line("1S: k")


def test_parse_dialogue_line_rejects_missing_colon():
    with pytest.raises(ValueError):
        parse_dialogue_line("S1 k")


def test_parse_dialogue_line_with_direction_parenthetical():
    parsed = parse_dialogue_line("S1 (slowly): q<′ k″ = ⟦.>⟧")
    assert parsed.speaker == "S1"
    assert parsed.direction == "slowly"
    assert parsed.utterance.mood is not None
    assert parsed.utterance.mood.raw == ".>"


def test_parse_dialogue_ignores_full_line_comments():
    text = "# heading\n// note\nS1: k\nS2: q<′"
    parsed = parse_dialogue(text)
    assert len(parsed.lines) == 2
    assert parsed.lines[0].speaker == "S1"
    assert parsed.lines[1].speaker == "S2"


def test_parse_dialogue_strips_trailing_comments():
    line = parse_dialogue_line("S1: q<′ k″ = ⟦.>⟧ # trailing")
    assert line.speaker == "S1"
    assert line.utterance.mood is not None
    assert line.utterance.mood.raw == ".>"

    line2 = parse_dialogue_line("S2: < k<′ ⟦?0⟧ // trailing")
    assert line2.speaker == "S2"
    assert line2.utterance.mood is not None
    assert line2.utterance.mood.raw == "?0"


@pytest.mark.skipif(not HAS_YAML, reason="PyYAML not installed")
def test_parse_dialogue_with_yaml_front_matter():
    text = """---
title: Sample
version: 1
speakers:
  S1: Adult
  S2: Child
---
S1: k
S2: q
"""
    parsed = parse_dialogue(text)
    assert parsed.metadata is not None
    assert parsed.metadata["title"] == "Sample"
    assert parsed.metadata["version"] == 1
    assert parsed.metadata["speakers"]["S1"] == "Adult"
    assert len(parsed.lines) == 2


@pytest.mark.skipif(not HAS_YAML, reason="PyYAML not installed")
def test_parse_dialogue_rejects_non_mapping_front_matter():
    with pytest.raises(ValueError):
        parse_dialogue("---\n- one\n- two\n---\nS1: k")
