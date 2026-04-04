from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.speech.audio_output import AudioRenderOptions, render_wav_to_mp3


def test_render_wav_to_mp3_invokes_ffmpeg(monkeypatch, tmp_path):
    wav_path = tmp_path / "input.wav"
    mp3_path = tmp_path / "nested" / "output.mp3"
    wav_path.write_bytes(b"RIFF")
    calls: list[list[str]] = []

    def _fake_run(cmd, check, stdout, stderr):
        calls.append(list(cmd))
        assert check is True
        assert stdout is subprocess.DEVNULL
        assert stderr is subprocess.DEVNULL
        mp3_path.write_bytes(b"ID3")

    monkeypatch.setattr("src.speech.audio_output.subprocess.run", _fake_run)

    result = render_wav_to_mp3(wav_path, mp3_path, AudioRenderOptions(sample_rate=22050, mp3_quality=4))

    assert result == mp3_path
    assert mp3_path.read_bytes() == b"ID3"
    assert calls == [[
        "ffmpeg",
        "-y",
        "-i",
        str(wav_path),
        "-codec:a",
        "libmp3lame",
        "-q:a",
        "4",
        str(mp3_path),
    ]]
