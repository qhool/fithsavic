from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mido

from src.speech.renderer import _contour_end_interval, write_score_to_midi
from src.pipeline.score_generation import generate_score_from_dialogue_text


def test_converging_moves_at_least_halfway_toward_adjacent_interval():
    end_interval = _contour_end_interval("converging", 12, None, 4)
    assert end_interval <= 8


def test_diverging_moves_away_from_adjacent_interval_by_at_least_halfway():
    end_interval = _contour_end_interval("diverging", 5, 12, None)
    assert abs(end_interval - 12) >= abs(5 - 12) + 4


def test_midi_contains_note_events_for_generated_chunks(tmp_path):
    score = generate_score_from_dialogue_text("S1: q'' [[?0]]")
    midi_path = tmp_path / "contour.mid"
    write_score_to_midi(score, midi_path)

    midi = mido.MidiFile(str(midi_path))
    note_ons = [msg for track in midi.tracks for msg in track if msg.type == "note_on" and msg.velocity > 0]
    pitches = {msg.note for msg in note_ons}
    assert note_ons, "Expected note_on events in generated MIDI"
    assert len(pitches) >= 2, "Expected both upper and lower dyad notes in generated MIDI"
