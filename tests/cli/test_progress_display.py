import io

from src.cli.progress_display import ProgressDisplay
from src.progress import ProgressUpdate


class _TTYBuffer(io.StringIO):
    def isatty(self) -> bool:
        return True


def test_progress_display_prints_readable_lines_for_non_tty_stream():
    stream = io.StringIO()
    display = ProgressDisplay("sample", stream=stream)

    display(ProgressUpdate(stage="score", percent=25.0, absolute="1/4 lines", detail="S1 u1"))
    display(ProgressUpdate(stage="score", percent=100.0, absolute="4/4 lines", detail="S1 u4"))

    output = stream.getvalue()
    assert "sample" in output
    assert "score" in output
    assert "1/4 lines" in output
    assert "4/4 lines" in output


def test_progress_display_redraws_multiple_active_lines_for_tty_stream():
    stream = _TTYBuffer()
    display = ProgressDisplay("sample", stream=stream)

    display(ProgressUpdate(stage="solve-audio", percent=100.0, absolute="4/4 steps", detail="S1 completed", task_id="solve-audio:S1"))
    first = stream.getvalue()
    assert "\x1b[1A" not in first
    assert "\x1b[2K" in first
    assert "solve-audio" in first

    display(ProgressUpdate(stage="solve-audio", percent=50.0, absolute="2/4 steps", detail="S2 solving", task_id="solve-audio:S2"))
    second = stream.getvalue()
    assert "\x1b[1A" in second
    assert "\x1b[2K" in second
    assert second.count("solve-audio") >= 2
    assert "S1 completed" in second
    assert "S2 solving" in second

    display.finish()
    finished = stream.getvalue()
    assert finished.endswith("\n")
