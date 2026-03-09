from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.audio_renderer import _contour_end_interval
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
