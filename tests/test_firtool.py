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
def test_firtool_generates_outputs_for_example_inputs(tmp_path: Path):
    out_dir = tmp_path / "generated"
    inputs = [
        ROOT / "examples" / "C1.fir",
        ROOT / "examples" / "C2.fir",
    ]

    subprocess.run(
        [str(ROOT / "firtool"), *(str(item) for item in inputs), "--out-dir", str(out_dir)],
        check=True,
        cwd=str(ROOT),
    )

    for item in inputs:
        stem = item.stem
        expected = [
            out_dir / f"{stem}.score.json",
            out_dir / f"{stem}.mid",
            out_dir / f"{stem}.wav",
            out_dir / f"{stem}.mp3",
            out_dir / f"{stem}.svg",
        ]
        for path in expected:
            assert path.exists(), f"Missing expected output: {path}"
            assert path.stat().st_size > 0, f"Output is empty: {path}"
