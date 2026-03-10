from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mido

from src.audio_renderer import _contour_end_interval, write_score_to_midi
from src.score_generator import generate_score_from_dialogue_text
from src.score_format import SyllableContour


def test_converging_moves_at_least_halfway_toward_adjacent_interval():
    # Current interval 12 semitones (octave), next interval 4 semitones.
    end_interval = _contour_end_interval(SyllableContour.CONVERGING, 12, None, 4)
    # Halfway target from 12 toward 4 is 8 semitones.
    assert end_interval <= 8


def test_diverging_moves_away_from_adjacent_interval_by_at_least_halfway():
    # Current interval 5 semitones, previous interval 12 semitones.
    # Diverging should move farther from 12 (toward smaller intervals here).
    end_interval = _contour_end_interval(SyllableContour.DIVERGING, 5, 12, None)
    # Distance to previous is 7; moving by at least half means >=4 semitones farther away.
    assert abs(end_interval - 12) >= abs(5 - 12) + 4


def test_midi_contains_pitch_bend_for_tune_contour(tmp_path):
    score = generate_score_from_dialogue_text("S1: q'' [[?0]]")
    midi_path = tmp_path / "contour.mid"
    write_score_to_midi(score, midi_path)

    midi = mido.MidiFile(str(midi_path))
    bends = [msg for track in midi.tracks for msg in track if msg.type == "pitchwheel"]
    nonzero = [msg for msg in bends if msg.pitch != 0]
    assert bends, "Expected pitchwheel events in generated MIDI"
    assert nonzero, "Expected non-zero pitchwheel events for rising tune contour"
