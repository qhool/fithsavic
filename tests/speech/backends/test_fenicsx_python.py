import json
import io
import os
from pathlib import Path
import statistics
import sys
import wave

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.progress import ProgressUpdate
from src.core.romanization import parse_dialogue
from src.core.speech_models import VocalMotor
from src.pipeline.score_generation import ScoreGenerationOptions, generate_score_from_parsed_dialogue
from src.pipeline.score_to_vocal_motor import translate_score_to_vocal_motor
from src.schemas.vocal_motor import VocalMotorControlData
from src.speech.backends import FenicsxPythonBackend
from src.speech.backends.base import CHANNEL_NAMES
from src.speech.backends.fenicsx.components.base import ComponentResult
from src.speech.backends.fenicsx.components.registry import register_component
from src.speech.backends.fenicsx.model import (
    BindingRef,
    ComponentInstanceDefinition,
    ComponentSpec,
    FenicsxModelWiring,
    FenicsxSimulationConfig,
    InputSpec,
    OutputSpec,
    ParameterSpec,
    WiringDefinition,
    load_default_simulation_config,
)
from src.speech.backends.fenicsx.wirings import compile_wiring_plan
from src.speech.backends.fenicsx.wirings.registry import register_wiring


FIXTURES_DIR = Path(__file__).resolve().parents[2] / "fixtures"
REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_fixture(name: str) -> dict:
    return json.loads((FIXTURES_DIR / name).read_text(encoding="utf-8"))


def _load_vocal_motor_fixture() -> VocalMotor:
    payload = VocalMotorControlData.model_validate(_load_fixture("vocal_motor_control_example.json"))
    return VocalMotor.from_schema(payload)


def _load_sample_dialogue_vocal_motor() -> VocalMotor:
    source_path = REPO_ROOT / "examples" / "sample_dialogue.fir"
    dialogue = parse_dialogue(source_path.read_text(encoding="utf-8"), source_path=source_path)
    score = generate_score_from_parsed_dialogue(
        dialogue,
        ScoreGenerationOptions(source_dir=str(REPO_ROOT)),
    )
    return translate_score_to_vocal_motor(score)


def _estimate_pitch_track(
    samples: tuple[float, ...],
    sample_rate: int,
    *,
    min_hz: float = 120.0,
    max_hz: float = 1000.0,
    window_s: float = 0.08,
    hop_s: float = 0.04,
) -> list[float]:
    window = max(32, int(round(window_s * sample_rate)))
    hop = max(16, int(round(hop_s * sample_rate)))
    min_lag = max(1, int(sample_rate / max_hz))
    max_lag = max(min_lag + 1, int(sample_rate / min_hz))
    pitches: list[float] = []

    for start in range(0, max(0, len(samples) - window), hop):
        frame = list(samples[start:start + window])
        mean = sum(frame) / len(frame)
        centered = [value - mean for value in frame]
        energy = sum(value * value for value in centered) / len(centered)
        if energy < 1e-5:
            continue

        best_lag = None
        best_score = 0.0
        for lag in range(min_lag, min(max_lag, len(centered) - 2)):
            score = 0.0
            left_energy = 0.0
            right_energy = 0.0
            for index in range(len(centered) - lag):
                left = centered[index]
                right = centered[index + lag]
                score += left * right
                left_energy += left * left
                right_energy += right * right
            denom = (left_energy * right_energy) ** 0.5
            if denom <= 1e-9:
                continue
            normalized = score / denom
            if normalized > best_score:
                best_score = normalized
                best_lag = lag
        if best_lag is not None and best_score > 0.35:
            pitches.append(sample_rate / best_lag)

    return pitches


def test_fenicsx_backend_render_speaker_range_samples_control_channels():
    backend = FenicsxPythonBackend(time_step=0.1)
    control = _load_vocal_motor_fixture()
    chunk = control.chunks[0]

    rendered = backend.render_speaker(control, "S1", start_chunk_id=chunk.id, end_chunk_id=chunk.id)

    assert rendered.backend_name == "fenicsx-python"
    assert rendered.speaker_id == chunk.speaker
    assert rendered.sample_times[0] == 0.0
    assert rendered.duration == chunk.duration
    assert rendered.sample_times[-1] == chunk.duration
    assert set(rendered.channels.keys()) >= {
        "respiration.air_sac_pressure_drive",
        "syrinx_left.labial_tension",
        "upper_tract.laryngeal_aperture",
        "jaw.position",
        "jaw.clack_drive",
    }
    assert len(rendered.channels["jaw.position"]) == len(rendered.sample_times)
    assert rendered.chunks[0].chunk_id == chunk.id


def test_fenicsx_backend_render_speaker_aggregates_absolute_timeline():
    backend = FenicsxPythonBackend(time_step=0.1)
    control = _load_vocal_motor_fixture()

    rendered = backend.render_speaker(control, "S1")

    assert rendered.backend_name == "fenicsx-python"
    assert rendered.speaker_id == "S1"
    assert rendered.sample_times[0] == 0.0
    assert rendered.sample_times[-1] == control.chunks[0].start + control.chunks[0].duration
    assert len(rendered.channels["respiration.air_sac_pressure_drive"]) == len(rendered.sample_times)
    assert rendered.clacks
    assert rendered.clacks[0].absolute_t == control.chunks[0].start + control.chunks[0].channels.jaw.clacks[0].t


def test_fenicsx_backend_render_speaker_supports_time_window():
    backend = FenicsxPythonBackend(time_step=0.1)
    control = _load_vocal_motor_fixture()

    rendered = backend.render_speaker(control, "S1", start_time=0.1, end_time=0.4)

    assert rendered.start == pytest.approx(0.1)
    assert rendered.duration == pytest.approx(0.3)
    assert rendered.sample_times[0] == 0.0
    assert rendered.sample_times[-1] == pytest.approx(0.3)


def test_fenicsx_backend_render_document_returns_per_speaker_results():
    backend = FenicsxPythonBackend(time_step=0.05)
    control = _load_vocal_motor_fixture()

    rendered = backend.render_document(control)

    assert rendered.backend_name == "fenicsx-python"
    assert set(rendered.speakers.keys()) == {"S1"}
    assert rendered.speakers["S1"].channels["jaw.clack_drive"]


def test_speech_backend_plan_normalizes_generated_gap_chunks():
    backend = FenicsxPythonBackend(time_step=0.05)
    control = _load_sample_dialogue_vocal_motor()

    plan = backend.plan_speaker_render(control, "S1")

    gap_ranges = [render_range for render_range in plan.ranges if render_range.kind == "gap"]
    assert gap_ranges
    assert any(render_range.chunk_id is not None for render_range in gap_ranges)
    assert any(render_range.respiration for render_range in gap_ranges)


def test_speech_backend_plan_adds_profile_fallback_for_uncovered_gaps():
    backend = FenicsxPythonBackend(time_step=0.05)
    control = _load_sample_dialogue_vocal_motor()
    control.chunks = [
        chunk
        for chunk in control.chunks
        if "generated_breath_gap" not in chunk.metadata.tags
    ]

    plan = backend.plan_speaker_render(control, "S1")

    fallback_gaps = [
        render_range
        for render_range in plan.ranges
        if render_range.kind == "gap" and render_range.chunk_id is None
    ]
    assert fallback_gaps
    assert any(render_range.respiration for render_range in fallback_gaps)
    assert any(render_range.respiration[0].gap_rate_hz is not None for render_range in fallback_gaps if render_range.respiration)


def test_speech_backend_plan_exposes_forward_compatible_respiration_fields():
    backend = FenicsxPythonBackend(time_step=0.05)
    control = _load_sample_dialogue_vocal_motor()

    plan = backend.plan_speaker_render(control, "S1")

    gap_range = next(render_range for render_range in plan.ranges if render_range.kind == "gap" and render_range.respiration)
    directive = gap_range.respiration[0]
    assert directive.phase_hint is None
    assert isinstance(directive.annotations, dict)
    assert "source" in directive.annotations


def test_fenicsx_backend_prefers_explicit_env_override(monkeypatch):
    expected = "/tmp/fenicsx-python"
    monkeypatch.setenv("FITHSAVIC_FENICSX_PYTHON", expected)

    backend = FenicsxPythonBackend()

    assert backend.resolve_python_executable() == Path(expected)


def test_fenicsx_backend_render_speaker_audio_invokes_worker(monkeypatch, tmp_path):
    backend = FenicsxPythonBackend(python_executable="/tmp/fake-fenicsx-python")
    control = _load_vocal_motor_fixture()
    output_wav = tmp_path / "speaker.wav"

    fake_sample_times = (0.0, 0.1, 0.2, 0.3)
    fake_channels = {
        channel_name: tuple(float(index) for index in range(len(fake_sample_times)))
        for channel_name in CHANNEL_NAMES
    }

    monkeypatch.setattr(
        "src.speech.backends.fenicsx.backend._audio_sample_times",
        lambda duration, sample_rate: fake_sample_times,
    )
    monkeypatch.setattr(
        "src.speech.backends.fenicsx.backend.evaluate_render_range_channels",
        lambda vocal_motor, render_range, sample_times: fake_channels,
    )

    class _FakePopen:
        def __init__(self, cmd, cwd, env, stdout, stderr, text, **kwargs):
            del stdout, stderr, text, kwargs
            assert cmd[0] == "/tmp/fake-fenicsx-python"
            assert cmd[1].endswith("_fenicsx_worker.py")
            assert cwd == backend.repo_root
            assert str(REPO_ROOT) in env["PYTHONPATH"].split(os.pathsep)
            assert env["UCX_TLS"] == "self"
            input_path = Path(cmd[2])
            wav_path = Path(cmd[3])
            diagnostics_path = Path(cmd[4])
            payload = json.loads(input_path.read_text(encoding="utf-8"))
            assert payload["sample_rate"] == 8000
            assert payload["speaker_id"] == "S1"
            assert payload["chunk_id"] == "speaker_S1"
            assert payload["simulation"]["active_wiring"] == "default"
            assert payload["channels"]["jaw.position"][:4] == [0.0, 1.0, 2.0, 3.0]
            assert all(value == 0.0 for value in payload["channels"]["jaw.position"][4:])
            wav_path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(wav_path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(8000)
                handle.writeframes((1000).to_bytes(2, byteorder="little", signed=True) * 32)
            diagnostics_path.write_text(
                json.dumps({"sample_rate": 8000, "sample_count": 32, "duration_s": 0.004, "metrics": {}}),
                encoding="utf-8",
            )
            self.returncode = None
            self.stdout = io.StringIO("PROGRESS|100.000000|32/32 steps|completed\n")
            self.stderr = io.StringIO("")
            self._polled = False

        def poll(self):
            if not self._polled:
                self._polled = True
                return None
            self.returncode = 0
            return self.returncode

        def communicate(self):
            self.returncode = 0
            return self.stdout.read(), self.stderr.read()

    monkeypatch.setattr("src.speech.backends.fenicsx.backend.subprocess.Popen", _FakePopen)

    rendered = backend.render_speaker_audio(control, "S1", sample_rate=8000, output_wav_path=output_wav)

    assert rendered.backend_name == "fenicsx-python"
    assert rendered.speaker_id == "S1"
    assert rendered.sample_rate == 8000
    assert rendered.wav_path == output_wav
    assert len(rendered.samples) == 32
    assert rendered.extra["diagnostics"]["sample_count"] == 32


def test_fenicsx_backend_render_speaker_audio_reports_stepwise_progress(monkeypatch):
    backend = FenicsxPythonBackend(python_executable="/tmp/fake-fenicsx-python")
    control = _load_vocal_motor_fixture()
    updates: list[ProgressUpdate] = []

    fake_sample_times = (0.0, 0.1, 0.2, 0.3)
    fake_channels = {
        channel_name: tuple(float(index) for index in range(len(fake_sample_times)))
        for channel_name in CHANNEL_NAMES
    }

    monkeypatch.setattr(
        "src.speech.backends.fenicsx.backend._audio_sample_times",
        lambda duration, sample_rate: fake_sample_times,
    )
    monkeypatch.setattr(
        "src.speech.backends.fenicsx.backend.evaluate_render_range_channels",
        lambda vocal_motor, render_range, sample_times: fake_channels,
    )
    class _ProgressPopen:
        def __init__(self, cmd, cwd, env, stdout, stderr, text, **kwargs):
            del cwd, env, stdout, stderr, text, kwargs
            self._wav_path = Path(cmd[3])
            self._diagnostics_path = Path(cmd[4])
            payload = json.loads(Path(cmd[2]).read_text(encoding="utf-8"))
            self._sample_rate = int(payload["sample_rate"])
            self.returncode = None
            self.stdout = io.StringIO(
                "PROGRESS|40.000000|4/10 steps|solving\n"
                "PROGRESS|100.000000|10/10 steps|completed\n"
            )
            self.stderr = io.StringIO("")
            self._polled = False
            self._wav_path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(self._wav_path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(self._sample_rate)
                handle.writeframes(b"\x00\x00" * 32)
            self._diagnostics_path.write_text(
                json.dumps(
                    {"sample_rate": self._sample_rate, "sample_count": 32, "duration_s": 0.004, "metrics": {}}
                ),
                encoding="utf-8",
            )

        def poll(self):
            if not self._polled:
                self._polled = True
                return None
            self.returncode = 0
            return self.returncode

        def communicate(self):
            self.returncode = 0
            return self.stdout.read(), self.stderr.read()

    monkeypatch.setattr("src.speech.backends.fenicsx.backend.subprocess.Popen", _ProgressPopen)

    rendered = backend.render_speaker_audio(
        control,
        "S1",
        sample_rate=8000,
        progress_callback=updates.append,
    )

    assert rendered.sample_rate == 8000
    assert updates[0].stage == "assemble-audio"
    assert any(update.stage == "assemble-audio" and update.percent == 100.0 for update in updates)
    assert any(
        update.stage == "solve-audio" and update.percent == 40.0 and update.absolute == "4/10 steps"
        for update in updates
    )
    assert any(update.stage == "solve-audio" and update.percent == 100.0 for update in updates)
    assert any(update.stage == "finalize-audio" and update.percent == 100.0 for update in updates)


@pytest.mark.skipif(
    os.environ.get("RUN_SAMPLE_DIALOG_TESTS") != "1",
    reason="Set RUN_SAMPLE_DIALOG_TESTS=1 to run the full sample dialogue backend render test",
)
def test_fenicsx_backend_render_document_audio_for_sample_dialogue(monkeypatch, tmp_path):
    backend = FenicsxPythonBackend(python_executable="/tmp/fake-fenicsx-python")
    vocal_motor = _load_sample_dialogue_vocal_motor()
    output_wav = tmp_path / "sample_dialogue.wav"
    worker_calls: list[tuple[str, str, int, int]] = []

    class _SampleDialoguePopen:
        def __init__(self, cmd, cwd, env, stdout, stderr, text, **kwargs):
            del stdout, stderr, text, kwargs
            assert cmd[0] == "/tmp/fake-fenicsx-python"
            assert cmd[1].endswith("_fenicsx_worker.py")
            assert cwd == backend.repo_root
            assert str(REPO_ROOT) in env["PYTHONPATH"].split(os.pathsep)
            assert env["UCX_TLS"] == "self"
            input_path = Path(cmd[2])
            wav_path = Path(cmd[3])
            diagnostics_path = Path(cmd[4])
            payload = json.loads(input_path.read_text(encoding="utf-8"))
            sample_count = len(payload["channels"]["jaw.position"])
            worker_calls.append((payload["speaker_id"], payload["chunk_id"], sample_count, len(payload.get("breaths", []))))

            wav_path.parent.mkdir(parents=True, exist_ok=True)
            frame = (750).to_bytes(2, byteorder="little", signed=True)
            with wave.open(str(wav_path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(payload["sample_rate"])
                handle.writeframes(frame * sample_count)

            diagnostics_path.write_text(
                json.dumps(
                    {
                        "sample_rate": payload["sample_rate"],
                        "sample_count": sample_count,
                        "duration_s": sample_count / payload["sample_rate"],
                        "metrics": {"worker_calls": len(worker_calls)},
                    }
                ),
                encoding="utf-8",
            )
            self.returncode = None
            self.stdout = io.StringIO(
                f"PROGRESS|100.000000|{sample_count}/{sample_count} steps|completed\n"
            )
            self.stderr = io.StringIO("")
            self._polled = False

        def poll(self):
            if not self._polled:
                self._polled = True
                return None
            self.returncode = 0
            return self.returncode

        def communicate(self):
            self.returncode = 0
            return self.stdout.read(), self.stderr.read()

    monkeypatch.setattr("src.speech.backends.fenicsx.backend.subprocess.Popen", _SampleDialoguePopen)

    rendered = backend.render_document_audio(
        vocal_motor,
        sample_rate=100,
        output_wav_path=output_wav,
    )

    assert rendered.backend_name == "fenicsx-python"
    assert rendered.wav_path == output_wav
    assert output_wav.exists()
    assert set(rendered.speakers.keys()) == {"S1", "S2"}
    assert len(worker_calls) == len(rendered.speakers)
    assert len(rendered.speakers["S1"].chunks) > len(rendered.speakers["S2"].chunks)
    assert len(rendered.samples) >= int(14.0 * 100)
    assert any(abs(sample) > 0 for sample in rendered.samples)
    assert any(breath_count > 0 for _, _, _, breath_count in worker_calls)


@pytest.mark.skipif(
    os.environ.get("RUN_SAMPLE_DIALOG_AUDIO_TESTS") != "1",
    reason="Set RUN_SAMPLE_DIALOG_AUDIO_TESTS=1 to run real audio analysis on the sample dialogue render",
)
def test_fenicsx_backend_sample_dialogue_audio_shows_pitch_variation():
    backend = FenicsxPythonBackend()
    vocal_motor = _load_sample_dialogue_vocal_motor()

    rendered = backend.render_document_audio(vocal_motor, sample_rate=4000)

    s1_track = rendered.speakers["S1"]
    s2_track = rendered.speakers["S2"]
    s1_pitches = _estimate_pitch_track(s1_track.samples, s1_track.sample_rate)
    s2_pitches = _estimate_pitch_track(s2_track.samples, s2_track.sample_rate)

    assert len(s1_pitches) >= 12
    assert len(s2_pitches) >= 4

    s1_low, s1_mid, s1_high = statistics.quantiles(s1_pitches, n=4, method="inclusive")
    s2_low, s2_mid, s2_high = statistics.quantiles(s2_pitches, n=4, method="inclusive")

    assert s1_high - s1_low >= 35.0
    assert s2_high - s2_low >= 35.0
    assert s2_mid > s1_mid


def test_fenicsx_load_default_simulation_config():
    simulation = load_default_simulation_config()

    assert simulation.active_wiring == "default"
    assert simulation.get_config_value("tract.source_gain") == pytest.approx(18.0)
    assert simulation.get_config_value("tone.tension_to_frequency_exponent") == pytest.approx(2.4)


def test_fenicsx_compile_wiring_plan_rejects_missing_config_value():
    class _ConfigOnlyComponent:
        spec = ComponentSpec(
            key="test_config_only_component",
            parameters=(ParameterSpec("value", "scalar"),),
            outputs=(OutputSpec("value", "scalar"),),
        )

        def run(self, *, inputs, parameters, runtime):
            del inputs, runtime
            return ComponentResult(outputs={"value": float(parameters["value"])}, metrics={})

    register_component("test_config_only_component", _ConfigOnlyComponent)
    wiring = WiringDefinition(
        key="test-missing-config",
        components=(
            ComponentInstanceDefinition(
                name="config_only",
                component_key="test_config_only_component",
                parameter_bindings={
                    "value": BindingRef("config_value", "missing.exponent"),
                },
            ),
        ),
    )

    with pytest.raises(ValueError, match="missing config value"):
        compile_wiring_plan(
            wiring=wiring,
            simulation_config=load_default_simulation_config(),
            available_sources={channel_name: "signal" for channel_name in CHANNEL_NAMES},
            speaker_payload={},
        )


def test_fenicsx_compile_wiring_plan_rejects_cycles():
    class _PassThroughComponent:
        spec = ComponentSpec(
            key="test_cycle_component",
            inputs=(InputSpec("signal", "signal"),),
            outputs=(OutputSpec("signal", "signal"),),
        )

        def run(self, *, inputs, parameters, runtime):
            del parameters, runtime
            return ComponentResult(outputs={"signal": inputs["signal"]}, metrics={"stub": 1.0})

    register_component("test_cycle_component", _PassThroughComponent)
    wiring = WiringDefinition(
        key="test-cycle",
        components=(
            ComponentInstanceDefinition(
                name="a",
                component_key="test_cycle_component",
                input_bindings={"signal": BindingRef("component_output", "b.signal")},
            ),
            ComponentInstanceDefinition(
                name="b",
                component_key="test_cycle_component",
                input_bindings={"signal": BindingRef("component_output", "a.signal")},
            ),
        ),
    )
    register_wiring(wiring)

    with pytest.raises(ValueError, match="dependency cycle"):
        compile_wiring_plan(
            wiring=wiring,
            simulation_config=FenicsxSimulationConfig(active_wiring=wiring.key, config={}),
            available_sources={channel_name: "signal" for channel_name in CHANNEL_NAMES},
            speaker_payload={},
        )


def test_fenicsx_worker_executes_declarative_graph():
    np = pytest.importorskip("numpy")

    from src.speech.backends.fenicsx.worker import simulate_payload

    class _SeedSourceComponent:
        spec = ComponentSpec(
            key="test_seed_source",
            parameters=(ParameterSpec("level", "scalar"),),
            outputs=(OutputSpec("signal", "signal"),),
        )

        def run(self, *, inputs, parameters, runtime):
            del inputs
            length = len(next(iter(runtime.payload["channels"].values())))
            return ComponentResult(
                outputs={"signal": np.full(length, float(parameters["level"]), dtype=float)},
                metrics={"level": float(parameters["level"])},
            )

    class _ScaleComponent:
        spec = ComponentSpec(
            key="test_scale_component",
            inputs=(InputSpec("signal", "signal"),),
            parameters=(ParameterSpec("multiplier", "scalar"),),
            outputs=(OutputSpec("audio", "signal"),),
        )

        def run(self, *, inputs, parameters, runtime):
            del runtime
            signal = np.asarray(inputs["signal"], dtype=float) * float(parameters["multiplier"])
            return ComponentResult(outputs={"audio": signal}, metrics={"peak": float(np.max(signal))})

    register_component("test_seed_source", _SeedSourceComponent)
    register_component("test_scale_component", _ScaleComponent)
    wiring = WiringDefinition(
        key="test-declarative-exec",
        components=(
            ComponentInstanceDefinition(
                name="seed",
                component_key="test_seed_source",
                parameter_bindings={"level": BindingRef("config_value", "stub.level")},
            ),
            ComponentInstanceDefinition(
                name="audio",
                component_key="test_scale_component",
                input_bindings={"signal": BindingRef("component_output", "seed.signal")},
                parameter_bindings={"multiplier": BindingRef("speaker_field", "test_scale")},
            ),
        ),
    )
    register_wiring(wiring)
    simulation = FenicsxSimulationConfig(active_wiring=wiring.key, config={"stub": {"level": 0.25}})
    payload = {
        "speaker_id": "S1",
        "chunk_id": "speaker_S1",
        "sample_rate": 10,
        "seed": 1,
        "speaker": {"test_scale": 2.0},
        "simulation": simulation.to_payload(),
        "channels": {channel_name: [0.0, 0.0, 0.0, 0.0] for channel_name in CHANNEL_NAMES},
        "clacks": [],
        "breaths": [],
    }

    samples, metrics = simulate_payload(payload, simulation_config=simulation)

    assert tuple(samples) == pytest.approx((0.5, 0.5, 0.5, 0.5))
    assert metrics["seed"]["level"] == pytest.approx(0.25)
    assert metrics["audio"]["peak"] == pytest.approx(0.5)
