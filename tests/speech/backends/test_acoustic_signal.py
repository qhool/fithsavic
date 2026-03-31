from pathlib import Path
import sys

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.speech.backends.acoustic_signal import (
    ClackSynthesisSettings,
    base_syrinx_frequencies,
    midi_to_hz,
    radiated_audio_from_pressure,
    synthesize_clack_burst,
)


def test_base_syrinx_frequencies_follow_speaker_register():
    left, right = base_syrinx_frequencies(60)

    assert left == pytest.approx(midi_to_hz(60) * 0.985)
    assert right == pytest.approx(midi_to_hz(60) * 1.015)
    assert left < right


def test_radiated_audio_from_pressure_removes_dc_and_crosses_zero():
    np = pytest.importorskip("numpy")
    sample_rate = 16000
    t = np.arange(0, 0.05, 1.0 / sample_rate, dtype=np.float64)
    pressure = 0.6 + 0.2 * np.sin(2.0 * np.pi * 440.0 * t)

    audio = radiated_audio_from_pressure(pressure, sample_rate)

    assert len(audio) == len(pressure)
    assert float(np.mean(audio)) == np.approx(0.0, abs=5e-2)
    assert float(np.min(audio)) < 0.0
    assert float(np.max(audio)) > 0.0
    assert float(np.max(np.abs(audio))) <= 0.85 + 1e-6


def test_synthesize_clack_burst_is_bipolar_and_front_loaded():
    np = pytest.importorskip("numpy")
    burst = synthesize_clack_burst(
        sample_rate=16000,
        closure_drive=0.95,
        seed=1234,
        settings=ClackSynthesisSettings(),
    )

    assert len(burst) > 0
    assert float(np.min(burst)) < 0.0
    assert float(np.max(burst)) > 0.0

    head_rms = float(np.sqrt(np.mean(np.square(burst[: max(8, len(burst) // 8)]))))
    tail_rms = float(np.sqrt(np.mean(np.square(burst[-max(8, len(burst) // 8):]))))
    assert head_rms > tail_rms
