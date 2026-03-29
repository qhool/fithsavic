from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.speech.audacity_labels import labels_from_score
from src.pipeline.score_generation import generate_score_from_dialogue_text


def test_labels_from_score_includes_utterance_and_word_rows():
    score = generate_score_from_dialogue_text("S1: k q")
    text = labels_from_score(score, include_words=True, include_syllables=False)
    rows = [line for line in text.strip().splitlines() if line]
    assert len(rows) == 3  # utterance + 2 words
    assert all(row.count("\t") == 2 for row in rows)
    assert "S1 u1" in rows[0]
    assert "w1 k" in rows[1]
    assert "w2 q" in rows[2]
