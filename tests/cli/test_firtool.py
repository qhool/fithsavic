from pathlib import Path
import io
import json
import shutil
import subprocess
from types import SimpleNamespace
import wave

import pytest


ROOT = Path(__file__).resolve().parents[2]


def _speakered_dialogue(tmp_path: Path) -> Path:
    speakers_dir = tmp_path / "speakers"
    speakers_dir.mkdir()
    (speakers_dir / "s1.json").write_text(
        json.dumps(
            {
                "id": "S1",
                "name": "Speaker One",
                "channel": 1,
                "instrument": "oboe",
                "base_register_midi": 60,
            }
        ),
        encoding="utf-8",
    )
    input_path = tmp_path / "tiny.fir"
    input_path.write_text(
        "---\n"
        "speakers:\n"
        "  S1:\n"
        "    path: speakers/s1.json\n"
        "---\n"
        "S1: k\n",
        encoding="utf-8",
    )
    return input_path


def _inline_speakered_dialogue(tmp_path: Path) -> Path:
    input_path = tmp_path / "tiny_inline.fir"
    input_path.write_text(
        "---\n"
        "speakers:\n"
        "  S1:\n"
        "    id: S1\n"
        "    name: Inline Speaker\n"
        "    channel: 1\n"
        "    instrument: oboe\n"
        "    base_register_midi: 60\n"
        "---\n"
        "S1: k\n",
        encoding="utf-8",
    )
    return input_path


def _audio_deps_available() -> bool:
    if shutil.which("fluidsynth") is None:
        return False
    if shutil.which("ffmpeg") is None:
        return False
    if not Path("/usr/share/sounds/sf2/FluidR3_GM.sf2").exists():
        return False
    return True


@pytest.mark.skipif(not _audio_deps_available(), reason="Missing fluidsynth/ffmpeg/soundfont for firtool audio pipeline")
def test_firtool_generates_outputs_for_input_via_midi_backend(tmp_path: Path):
    out_dir = tmp_path / "generated"
    input_path = tmp_path / "tiny.fir"
    input_path.write_text("S1: k\n", encoding="utf-8")

    subprocess.run(
        [str(ROOT / "firtool"), "render", str(input_path), "--out-dir", str(out_dir), "--backend", "midi"],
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


def test_firtool_render_uses_fenicsx_backend_by_default(monkeypatch, tmp_path: Path):
    from src.cli import firtool as firtool_module

    out_dir = tmp_path / "generated"
    input_path = tmp_path / "tiny.fir"
    input_path.write_text("S1: k\n", encoding="utf-8")

    def _write_silent_wav(path: Path, frame_count: int = 32) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(16000)
            handle.writeframes(b"\x00\x00" * frame_count)

    class DummyFenicsxBackend:
        def __init__(
            self,
            *,
            python_executable=None,
            time_step=1.0 / 1000.0,
            simulation_config=None,
            acoustic_settings=None,
        ):
            del time_step, simulation_config, acoustic_settings
            self.python_executable = python_executable

        def render_document_audio(
            self,
            vocal_motor,
            *,
            sample_rate=16000,
            output_wav_path=None,
            output_parts_dir=None,
            keep_chunk_wavs=False,
            progress_callback=None,
        ):
            assert vocal_motor.chunks
            assert keep_chunk_wavs is False
            if progress_callback is not None:
                for stage, percent, absolute, detail in (
                    ("render", 100.0, "1/1 speakers", "S1"),
                    ("assemble-audio", 100.0, "1/1 chunks", "S1 u1"),
                    ("solve-audio", 100.0, "S1 worker", "completed"),
                    ("finalize-audio", 100.0, "1/1 steps", "S1 speaker wav"),
                    ("write-parts", 100.0, "1/1 speakers", "S1"),
                    ("mix-document", 100.0, "1/1 mix", "combined"),
                    ("write-master", 100.0, "1/1 files", "tiny.wav"),
                ):
                    progress_callback(
                        firtool_module.ProgressUpdate(
                            stage=stage,
                            percent=percent,
                            absolute=absolute,
                            detail=detail,
                        )
                    )
            if output_wav_path is not None:
                _write_silent_wav(Path(output_wav_path))
            speaker_wav_path = None
            if output_parts_dir is not None:
                speaker_wav_path = Path(output_parts_dir) / "S1.wav"
                _write_silent_wav(speaker_wav_path)
            return SimpleNamespace(
                samples=(0.0,) * 32,
                sample_rate=sample_rate,
                speakers={"S1": SimpleNamespace(samples=(0.0,) * 32, wav_path=speaker_wav_path)},
            )

    def _fake_mp3(wav_path, mp3_path, audio_options):
        del wav_path, audio_options
        Path(mp3_path).write_bytes(b"ID3")

    monkeypatch.setattr(firtool_module, "FenicsxPythonBackend", DummyFenicsxBackend)
    monkeypatch.setattr(firtool_module, "render_wav_to_mp3", _fake_mp3)
    progress_stream = io.StringIO()
    monkeypatch.setattr(firtool_module.sys, "stdout", progress_stream)

    result = firtool_module.main(["render", str(input_path), "--out-dir", str(out_dir)])

    assert result == 0
    output_text = progress_stream.getvalue()
    assert "score" in output_text
    assert "vocal-motor" in output_text
    assert "render" in output_text
    assert "assemble-audio" in output_text
    assert "solve-audio" in output_text
    assert "finalize-audio" in output_text
    expected = [
        out_dir / "tiny.score.json",
        out_dir / "tiny.vocal_motor.json",
        out_dir / "tiny.wav",
        out_dir / "tiny.mp3",
        out_dir / "tiny.labels.txt",
        out_dir / "tiny.svg",
        out_dir / "tiny.tracks" / "S1.wav",
        out_dir / "tiny.tracks" / "labels" / "S1.labels.txt",
    ]
    for path in expected:
        assert path.exists(), f"Missing expected output: {path}"
        assert path.stat().st_size > 0, f"Output is empty: {path}"


def test_firtool_render_passes_fenicsx_sim_config(monkeypatch, tmp_path: Path):
    from src.cli import firtool as firtool_module

    out_dir = tmp_path / "generated"
    input_path = tmp_path / "tiny.fir"
    input_path.write_text("S1: k\n", encoding="utf-8")
    captured: list[str | None] = []

    class DummyFenicsxBackend:
        def __init__(self, *, python_executable=None, time_step=1.0 / 1000.0, simulation_config=None, acoustic_settings=None):
            del python_executable, time_step, acoustic_settings
            captured.append(simulation_config)

        def render_document_audio(
            self,
            vocal_motor,
            *,
            sample_rate=16000,
            output_wav_path=None,
            output_parts_dir=None,
            keep_chunk_wavs=False,
            progress_callback=None,
        ):
            del vocal_motor, keep_chunk_wavs, progress_callback, sample_rate
            if output_wav_path is not None:
                output_wav_path.parent.mkdir(parents=True, exist_ok=True)
                with wave.open(str(output_wav_path), "wb") as handle:
                    handle.setnchannels(1)
                    handle.setsampwidth(2)
                    handle.setframerate(16000)
                    handle.writeframes(b"\x00\x00" * 8)
            if output_parts_dir is not None:
                speaker_wav_path = Path(output_parts_dir) / "S1.wav"
                speaker_wav_path.parent.mkdir(parents=True, exist_ok=True)
                with wave.open(str(speaker_wav_path), "wb") as handle:
                    handle.setnchannels(1)
                    handle.setsampwidth(2)
                    handle.setframerate(16000)
                    handle.writeframes(b"\x00\x00" * 8)
            return SimpleNamespace(
                samples=(0.0,) * 8,
                sample_rate=16000,
                speakers={"S1": SimpleNamespace(samples=(0.0,) * 8, wav_path=Path(output_parts_dir) / "S1.wav")},
            )

    monkeypatch.setattr(firtool_module, "FenicsxPythonBackend", DummyFenicsxBackend)
    monkeypatch.setattr(firtool_module, "render_wav_to_mp3", lambda wav_path, mp3_path, audio_options: Path(mp3_path).write_bytes(b"ID3"))

    result = firtool_module.main(
        [
            "render",
            str(input_path),
            "--out-dir",
            str(out_dir),
            "--fenicsx-sim-config",
            "/tmp/test-simulation.toml",
        ]
    )

    assert result == 0
    assert captured == ["/tmp/test-simulation.toml"]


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


def test_firtool_score_subcommand_preserves_input_speaker_reference_by_default(tmp_path: Path):
    out_dir = tmp_path / "generated"
    input_path = _speakered_dialogue(tmp_path)

    subprocess.run(
        [str(ROOT / "firtool"), "score", str(input_path), "--out-dir", str(out_dir)],
        check=True,
        cwd=str(ROOT),
    )

    score_path = out_dir / "tiny.score.json"
    payload = json.loads(score_path.read_text(encoding="utf-8"))

    assert payload["speakers"]["type"] == "external_file"
    assert payload["speakers"]["path"] == "../speakers/s1.json"
    assert not (out_dir / "tiny.speakers.json").exists()


def test_firtool_score_subcommand_inlines_when_input_speakers_are_inline(tmp_path: Path):
    out_dir = tmp_path / "generated"
    input_path = _inline_speakered_dialogue(tmp_path)

    subprocess.run(
        [str(ROOT / "firtool"), "score", str(input_path), "--out-dir", str(out_dir)],
        check=True,
        cwd=str(ROOT),
    )

    score_path = out_dir / "tiny_inline.score.json"
    payload = json.loads(score_path.read_text(encoding="utf-8"))

    assert "type" not in payload["speakers"]
    assert payload["speakers"]["S1"]["name"] == "Inline Speaker"


def test_firtool_score_subcommand_can_embed_speakers(tmp_path: Path):
    out_dir = tmp_path / "generated"
    input_path = _speakered_dialogue(tmp_path)

    subprocess.run(
        [
            str(ROOT / "firtool"),
            "score",
            str(input_path),
            "--out-dir",
            str(out_dir),
            "--embed-speakers",
        ],
        check=True,
        cwd=str(ROOT),
    )

    score_path = out_dir / "tiny.score.json"
    payload = json.loads(score_path.read_text(encoding="utf-8"))

    assert "type" not in payload["speakers"]
    assert payload["speakers"]["S1"]["name"] == "Speaker One"
    assert not (out_dir / "tiny.speakers.json").exists()


def test_firtool_vocal_motor_subcommand_resolves_external_score_speakers(tmp_path: Path):
    out_dir = tmp_path / "generated"
    input_path = _speakered_dialogue(tmp_path)

    subprocess.run(
        [str(ROOT / "firtool"), "score", str(input_path), "--out-dir", str(out_dir)],
        check=True,
        cwd=str(ROOT),
    )
    subprocess.run(
        [str(ROOT / "firtool"), "vocal-motor", str(out_dir / "tiny.score.json"), "--out-dir", str(out_dir)],
        check=True,
        cwd=str(ROOT),
    )

    output_path = out_dir / "tiny.vocal_motor.json"
    payload = json.loads(output_path.read_text(encoding="utf-8"))

    assert payload["speakers"]["type"] == "external_file"
    assert payload["speakers"]["path"] == "../speakers/s1.json"
