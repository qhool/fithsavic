from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _audio_deps_available() -> bool:
    if shutil.which("fluidsynth") is None:
        return False
    if shutil.which("ffmpeg") is None:
        return False
    if not Path("/usr/share/sounds/sf2/FluidR3_GM.sf2").exists():
        return False
    return True


@pytest.mark.skipif(not _audio_deps_available(), reason="Missing fluidsynth/ffmpeg/soundfont for firtool audio pipeline")
def test_firtool_generates_outputs_for_input(tmp_path: Path):
    out_dir = tmp_path / "generated"
    input_path = tmp_path / "tiny.fir"
    input_path.write_text("S1: k\n", encoding="utf-8")

    subprocess.run(
        [str(ROOT / "firtool"), str(input_path), "--out-dir", str(out_dir)],
        check=True,
        cwd=str(ROOT),
    )

    stem = input_path.stem
    expected = [
        out_dir / f"{stem}.score.json",
        out_dir / f"{stem}.mid",
        out_dir / f"{stem}.wav",
        out_dir / f"{stem}.mp3",
        out_dir / f"{stem}.labels.txt",
        out_dir / f"{stem}.svg",
    ]
    for path in expected:
        assert path.exists(), f"Missing expected output: {path}"
        assert path.stat().st_size > 0, f"Output is empty: {path}"

    tracks_dir = out_dir / f"{stem}.tracks"
    track_wavs = [
        tracks_dir / "S1.high.wav",
        tracks_dir / "S1.low.wav",
        tracks_dir / "S1.clack.wav",
    ]
    track_midis = [
        tracks_dir / "midi" / "S1.high.mid",
        tracks_dir / "midi" / "S1.low.mid",
        tracks_dir / "midi" / "S1.clack.mid",
    ]
    track_labels = [
        tracks_dir / "labels" / "S1.high.labels.txt",
        tracks_dir / "labels" / "S1.low.labels.txt",
        tracks_dir / "labels" / "S1.clack.labels.txt",
    ]
    for path in track_wavs + track_midis + track_labels:
        assert path.exists(), f"Missing expected track output: {path}"
        assert path.stat().st_size > 0, f"Track output is empty: {path}"


def test_firtool_writing_subcommand_generates_svg(tmp_path: Path):
    out_dir = tmp_path / "generated"
    input_path = tmp_path / "tiny.dsl"
    input_path.write_text(
        '[{"id":"C1","radials":[{"onset":"soft","curvature":"cw","separationIndicator":2}]}]',
        encoding="utf-8",
    )

    subprocess.run(
        [str(ROOT / "firtool"), "writing", str(input_path), "--out-dir", str(out_dir)],
        check=True,
        cwd=str(ROOT),
    )

    output_path = out_dir / "tiny.svg"
    assert output_path.exists()
    assert output_path.stat().st_size > 0
    assert "<svg" in output_path.read_text(encoding="utf-8")
