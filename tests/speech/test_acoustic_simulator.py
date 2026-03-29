import json
from pathlib import Path
import shutil
import sys
import wave

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.speech.acoustic_simulator import build_stub_simulator, render_vocal_motor_to_wav
from src.speech.vocal_motor_compiler import STUB_SIGNAL_PERIODS
from src.core.speech_models import VocalMotor
from src.schemas.vocal_motor import VocalMotorControlData


FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def _load_vocal_motor_fixture() -> VocalMotor:
    payload = VocalMotorControlData.model_validate(_load_fixture("vocal_motor_control_example.json"))
    return VocalMotor.from_schema(payload)


def test_stub_signal_periods_make_tension_faster_than_jaw_motion():
    assert STUB_SIGNAL_PERIODS["syrinx_left.labial_tension"] < STUB_SIGNAL_PERIODS["jaw.position"]
    assert STUB_SIGNAL_PERIODS["syrinx_right.labial_tension"] < STUB_SIGNAL_PERIODS["tongue.protraction"]


@pytest.mark.skipif(shutil.which("g++") is None, reason="Missing g++ for C++ acoustic simulator build")
def test_build_stub_simulator_generates_cpp_source_and_executable(tmp_path):
    control = _load_vocal_motor_fixture()

    build = build_stub_simulator(control, tmp_path / "build")

    assert build.generated_source_path.exists()
    assert build.executable_path.exists()

    generated_cpp = build.generated_source_path.read_text(encoding="utf-8")
    assert "const std::vector<ChunkSpec> kStubChunks" in generated_cpp
    assert '"vm1"' in generated_cpp
    assert '"S1"' in generated_cpp


@pytest.mark.skipif(shutil.which("g++") is None, reason="Missing g++ for C++ acoustic simulator build")
def test_render_vocal_motor_to_wav_writes_non_silent_audio(tmp_path):
    control = _load_vocal_motor_fixture()
    wav_path = tmp_path / "render.wav"

    artifacts = render_vocal_motor_to_wav(
        control,
        wav_path,
        build_dir=tmp_path / "build",
        sample_rate=16000,
    )

    assert artifacts.wav_path.exists()
    with wave.open(str(artifacts.wav_path), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == 16000
        assert 11200 <= handle.getnframes() <= 12800
        frames = handle.readframes(handle.getnframes())

    assert any(byte != 0 for byte in frames)
