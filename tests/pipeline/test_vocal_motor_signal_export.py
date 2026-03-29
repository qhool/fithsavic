import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.core.speech_models import VocalMotor
from src.pipeline.vocal_motor_signal_export import (
    DEFAULT_SIGNAL_SAMPLE_RATE,
    export_vocal_motor_to_speaker_flac,
    sample_speaker_signals,
)
from src.schemas.vocal_motor import VocalMotorControlData


FIXTURES_DIR = Path(__file__).resolve().parents[1] / "fixtures"


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def _load_vocal_motor_fixture() -> VocalMotor:
    payload = VocalMotorControlData.model_validate(_load_fixture("vocal_motor_control_example.json"))
    return VocalMotor.from_schema(payload)


def test_sample_speaker_signals_builds_1khz_multichannel_frames():
    control = _load_vocal_motor_fixture()

    sampled = sample_speaker_signals(control, "S1")

    assert sampled.sample_rate == DEFAULT_SIGNAL_SAMPLE_RATE
    assert sampled.frame_count == 700
    assert sampled.channel_names[-1] == "jaw.clack_drive"
    assert sampled.channel_frames["respiration.air_sac_pressure_drive"][0] == pytest.approx(0.55)
    assert sampled.channel_frames["jaw.clack_drive"][120] == pytest.approx(0.95)
    assert sampled.channel_frames["jaw.clack_drive"][480] == pytest.approx(0.45)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="Missing ffmpeg for FLAC export")
def test_export_vocal_motor_to_speaker_flac_writes_1khz_flac(tmp_path):
    control = _load_vocal_motor_fixture()

    artifacts = export_vocal_motor_to_speaker_flac(control, tmp_path)

    assert len(artifacts) == 1
    artifact = artifacts[0]
    assert artifact.flac_path.exists()
    assert artifact.flac_path.suffix == ".flac"
    assert artifact.physical_channel_count == 6

    probe = subprocess.run(
        [
            shutil.which("ffprobe") or "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=sample_rate,channels",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(artifact.flac_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    sample_rate, channels = probe.stdout.strip().splitlines()
    assert int(sample_rate) == 1000
    assert int(channels) == artifact.physical_channel_count
