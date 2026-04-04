from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
import tomllib

from src.core.speech_models import Speaker, VocalMotor
from src.logging_utils import get_logger
from src.progress import ProgressCallback, emit_progress
from src.speech.backends.base import (
    CHANNEL_NAMES,
    ChunkAudioRenderResult,
    SpeakerAudioRenderResult,
    SpeakerRenderPlan,
    SpeakerRenderRange,
    SpeechBackend,
    _range_clack_events,
    _speaker_stage_task_id,
    _write_wav,
    evaluate_render_range_channels,
)
from src.speech.backends.fenicsx.model import (
    FenicsxAcousticSettings,
    FenicsxModelWiring,
    FenicsxSimulationConfig,
    _audio_sample_times,
    _read_wav_samples,
    _series_summary,
    _stable_seed,
    default_simulation_config_path,
    default_fenicsx_model_wiring,
    legacy_simulation_overrides,
    load_default_simulation_config,
)


logger = get_logger(__name__)
WORKER_PROGRESS_PREFIX = "PROGRESS"


@dataclass(frozen=True)
class PlannedRangeSlice:
    render_range: SpeakerRenderRange
    start_index: int
    end_index: int


@dataclass(frozen=True)
class CompiledSpeakerPlan:
    payload: dict[str, object]
    range_slices: tuple[PlannedRangeSlice, ...]
    clacks: tuple[dict[str, float | str], ...]
    breaths: tuple[dict[str, float | str], ...]


class FenicsxPythonBackend(SpeechBackend):
    name = "fenicsx-python"

    def __init__(
        self,
        *,
        time_step: float = 1.0 / 1000.0,
        python_executable: str | Path | None = None,
        simulation_config: FenicsxSimulationConfig | str | Path | None = None,
        acoustic_settings: FenicsxAcousticSettings | None = None,
        model: FenicsxModelWiring | None = None,
    ) -> None:
        super().__init__(time_step=time_step)
        self._python_executable = Path(python_executable) if python_executable is not None else None
        self.simulation_config = self._resolve_simulation_config(
            simulation_config=simulation_config,
            acoustic_settings=acoustic_settings,
            model=model,
        )
        self.acoustic_settings = acoustic_settings or FenicsxAcousticSettings()
        self.model = model or default_fenicsx_model_wiring()
        logger.info(
            "Initialized FEniCSx backend time_step=%s explicit_python=%s wiring=%s sim_config=%s",
            self.time_step,
            self._python_executable,
            self.simulation_config.active_wiring,
            self.simulation_config.source_path or default_simulation_config_path(),
        )

    @property
    def fenicsx_available(self) -> bool:
        return importlib.util.find_spec("dolfinx") is not None

    @property
    def repo_root(self) -> Path:
        return Path(__file__).resolve().parents[4]

    @property
    def worker_script_path(self) -> Path:
        return self.repo_root / "src" / "speech" / "backends" / "_fenicsx_worker.py"

    @property
    def local_config_path(self) -> Path:
        return self.repo_root / "fithsavic.local.toml"

    def _worker_environment(self) -> dict[str, str]:
        env = dict(os.environ)
        repo_root = str(self.repo_root)
        existing_pythonpath = env.get("PYTHONPATH")
        if existing_pythonpath:
            env["PYTHONPATH"] = os.pathsep.join((repo_root, existing_pythonpath))
        else:
            env["PYTHONPATH"] = repo_root
        env.setdefault("UCX_TLS", "self")
        return env

    def _resolve_simulation_config(
        self,
        *,
        simulation_config: FenicsxSimulationConfig | str | Path | None,
        acoustic_settings: FenicsxAcousticSettings | None,
        model: FenicsxModelWiring | None,
    ) -> FenicsxSimulationConfig:
        if isinstance(simulation_config, FenicsxSimulationConfig):
            resolved = simulation_config
        elif simulation_config is not None:
            resolved = FenicsxSimulationConfig.from_path(simulation_config)
        else:
            resolved = load_default_simulation_config()
        active_wiring, config_updates = legacy_simulation_overrides(
            acoustic_settings=acoustic_settings,
            model=model,
        )
        if active_wiring or config_updates:
            resolved = resolved.with_overrides(active_wiring=active_wiring, config_updates=config_updates)
        return resolved

    def resolve_python_executable(self) -> Path:
        if self._python_executable is not None:
            logger.debug("Using explicit FEniCSx python executable %s", self._python_executable)
            return self._python_executable

        env_python = os.environ.get("FITHSAVIC_FENICSX_PYTHON")
        if env_python:
            logger.info("Using FEniCSx python from env var %s", env_python)
            return Path(env_python)

        if self.local_config_path.exists():
            payload = tomllib.loads(self.local_config_path.read_text(encoding="utf-8"))
            conda = payload.get("conda", {})
            miniforge_path = conda.get("miniforge_path")
            env_name = conda.get("env_name")
            if isinstance(miniforge_path, str) and isinstance(env_name, str):
                candidate = Path(miniforge_path) / "envs" / env_name / "bin" / "python"
                if candidate.exists():
                    logger.info("Resolved FEniCSx python from local config path=%s", candidate)
                    return candidate
                logger.warning("Configured FEniCSx python does not exist at %s", candidate)

        if self.fenicsx_available:
            logger.warning("Falling back to current interpreter for FEniCSx backend: %s", sys.executable)
            return Path(sys.executable)

        logger.critical("Failed to resolve any FEniCSx Python interpreter")
        raise FileNotFoundError(
            "unable to resolve a FEniCSx Python interpreter; set FITHSAVIC_FENICSX_PYTHON "
            "or configure fithsavic.local.toml"
        )

    def _speaker_schema(self, vocal_motor: VocalMotor, speaker_id: str) -> dict[str, object] | None:
        if vocal_motor.speakers is None or not isinstance(vocal_motor.speakers, dict):
            logger.debug("No inline speaker schema available for speaker=%s", speaker_id)
            return None
        speaker = vocal_motor.speakers.get(speaker_id)
        if not isinstance(speaker, Speaker):
            logger.warning("Speaker metadata missing or unresolved for speaker=%s", speaker_id)
            return None
        schema = speaker.to_schema().model_dump(mode="json", by_alias=True, exclude_none=True)
        logger.debug("Serialized speaker metadata for speaker=%s keys=%s", speaker_id, sorted(schema.keys()))
        return schema

    def _compile_speaker_plan(
        self,
        vocal_motor: VocalMotor,
        plan: SpeakerRenderPlan,
        *,
        sample_rate: int,
        progress_callback: ProgressCallback | None = None,
    ) -> CompiledSpeakerPlan:
        total_duration = plan.window_end - plan.window_start
        total_length = max(1, int(round(total_duration * sample_rate)))
        total_ranges = max(1, len(plan.ranges))
        channels = {channel_name: [0.0] * total_length for channel_name in CHANNEL_NAMES}
        clacks: list[dict[str, float | str]] = []
        breaths: list[dict[str, float | str]] = []
        range_slices: list[PlannedRangeSlice] = []

        emit_progress(
            progress_callback,
            task_id=_speaker_stage_task_id("assemble-audio", plan.speaker_id),
            stage="assemble-audio",
            percent=0.0,
            absolute=f"0/{total_ranges} ranges",
            detail=plan.speaker_id,
        )
        for index, render_range in enumerate(plan.ranges, start=1):
            range_times = _audio_sample_times(render_range.duration, sample_rate)
            range_channels = evaluate_render_range_channels(vocal_motor, render_range, range_times)
            start_index = int(round((render_range.start - plan.window_start) * sample_rate))
            rendered_length = len(next(iter(range_channels.values()))) if range_channels else 0
            end_index = min(total_length, start_index + rendered_length)
            for channel_name, series in range_channels.items():
                writable = min(end_index - start_index, len(series))
                channels[channel_name][start_index:end_index] = list(series[:writable])
            for clack in _range_clack_events(render_range):
                clacks.append(
                    {
                        "speaker_id": clack.speaker_id,
                        "chunk_id": clack.chunk_id,
                        "absolute_t": clack.absolute_t,
                        "local_t": clack.absolute_t - plan.window_start,
                        "closure_drive": clack.closure_drive,
                    }
                )
            for directive in render_range.respiration:
                breaths.append(
                    {
                        "start": (render_range.start - plan.window_start) + directive.start,
                        "duration": directive.duration,
                        "drive": directive.drive,
                        "nasal_fraction": directive.nasal_fraction,
                        "phase_hint": directive.phase_hint,
                        "gap_rate_hz": directive.gap_rate_hz,
                    }
                )
            range_slices.append(
                PlannedRangeSlice(
                    render_range=render_range,
                    start_index=start_index,
                    end_index=end_index,
                )
            )
            emit_progress(
                progress_callback,
                task_id=_speaker_stage_task_id("assemble-audio", plan.speaker_id),
                stage="assemble-audio",
                percent=(100.0 * index / total_ranges),
                absolute=f"{index}/{total_ranges} ranges",
                detail=f"{plan.speaker_id} {render_range.range_id}",
            )

        payload = {
            "speaker_id": plan.speaker_id,
            "chunk_id": f"speaker_{plan.speaker_id}",
            "sample_rate": sample_rate,
            "seed": _stable_seed(plan.speaker_id, "speaker", str(sample_rate)),
            "speaker": self._speaker_schema(vocal_motor, plan.speaker_id),
            "simulation": self.simulation_config.to_payload(),
            "channels": {channel_name: series for channel_name, series in channels.items()},
            "clacks": clacks,
            "breaths": breaths,
        }
        logger.info(
            "Compiled FEniCSx speaker payload speaker=%s ranges=%d clacks=%d breaths=%d",
            plan.speaker_id,
            len(plan.ranges),
            len(clacks),
            len(breaths),
        )
        logger.debug(
            "Speaker=%s jaw.position %s",
            plan.speaker_id,
            _series_summary(payload["channels"]["jaw.position"]),
        )
        return CompiledSpeakerPlan(
            payload=payload,
            range_slices=tuple(range_slices),
            clacks=tuple(clacks),
            breaths=tuple(breaths),
        )

    def _render_worker_payload(
        self,
        *,
        payload: dict[str, object],
        output_wav_path: str | Path | None = None,
        progress_callback: ProgressCallback | None = None,
        progress_detail: str = "worker",
    ) -> tuple[tuple[float, ...], dict[str, object], Path | None]:
        python_executable = self.resolve_python_executable()
        diagnostics: dict[str, object]
        with tempfile.TemporaryDirectory(prefix=f"fithsavic-fenicsx-{payload['chunk_id']}-") as tmp_dir:
            tmp_path = Path(tmp_dir)
            input_path = tmp_path / "chunk.json"
            wav_path = Path(output_wav_path) if output_wav_path is not None else tmp_path / "chunk.wav"
            diagnostics_path = tmp_path / "diagnostics.json"
            logger.debug("Writing FEniCSx worker payload to %s", input_path)
            input_path.write_text(json.dumps(payload), encoding="utf-8")
            logger.info(
                "Launching FEniCSx worker chunk=%s python=%s wiring=%s",
                payload["chunk_id"],
                python_executable,
                payload.get("simulation", {}).get("active_wiring")
                if isinstance(payload.get("simulation"), dict)
                else self.simulation_config.active_wiring,
            )
            process = subprocess.Popen(
                [
                    str(python_executable),
                    str(self.worker_script_path),
                    str(input_path),
                    str(wav_path),
                    str(diagnostics_path),
                ],
                cwd=self.repo_root,
                env=self._worker_environment(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            stdout_queue: queue.Queue[str] = queue.Queue()
            stderr_queue: queue.Queue[str] = queue.Queue()

            def _pump_stream(stream, output_queue: queue.Queue[str]) -> None:
                if stream is None:
                    return
                for line in stream:
                    output_queue.put(line)

            stdout_thread = threading.Thread(
                target=_pump_stream,
                args=(process.stdout, stdout_queue),
                daemon=True,
            )
            stderr_thread = threading.Thread(
                target=_pump_stream,
                args=(process.stderr, stderr_queue),
                daemon=True,
            )
            stdout_thread.start()
            stderr_thread.start()

            last_progress: tuple[float, str, str] | None = None
            stdout_lines: list[str] = []
            stderr_lines: list[str] = []

            def _drain_worker_streams() -> None:
                nonlocal last_progress
                while True:
                    try:
                        line = stdout_queue.get_nowait()
                    except queue.Empty:
                        break
                    stripped = line.strip()
                    if not stripped:
                        continue
                    if stripped.startswith(f"{WORKER_PROGRESS_PREFIX}|"):
                        _, percent_text, absolute, detail = stripped.split("|", 3)
                        current_progress = (float(percent_text), absolute, detail)
                        if current_progress != last_progress:
                            emit_progress(
                                progress_callback,
                                task_id=_speaker_stage_task_id("solve-audio", progress_detail),
                                stage="solve-audio",
                                percent=current_progress[0],
                                absolute=current_progress[1],
                                detail=f"{progress_detail} {current_progress[2]}".strip(),
                            )
                            last_progress = current_progress
                    else:
                        stdout_lines.append(stripped)
                while True:
                    try:
                        line = stderr_queue.get_nowait()
                    except queue.Empty:
                        break
                    stripped = line.strip()
                    if stripped:
                        stderr_lines.append(stripped)

            while True:
                _drain_worker_streams()
                if process.poll() is not None:
                    break
                time.sleep(0.1)
            stdout_thread.join(timeout=1.0)
            stderr_thread.join(timeout=1.0)
            _drain_worker_streams()
            if process.returncode != 0:
                logger.critical(
                    "FEniCSx worker failed chunk=%s returncode=%d stderr=%s",
                    payload["chunk_id"],
                    process.returncode,
                    "\n".join(stderr_lines).strip() or "\n".join(stdout_lines).strip(),
                )
                raise RuntimeError(
                    "fenicsx worker failed with exit code "
                    f"{process.returncode}: "
                    f"{'\n'.join(stderr_lines).strip() or '\n'.join(stdout_lines).strip()}"
                )
            diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
            samples = _read_wav_samples(wav_path)
        return samples, diagnostics, (Path(output_wav_path) if output_wav_path is not None else None)

    def _render_speaker_plan_audio(
        self,
        vocal_motor: VocalMotor,
        plan: SpeakerRenderPlan,
        *,
        sample_rate: int = 16000,
        output_wav_path: str | Path | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> SpeakerAudioRenderResult:
        if sample_rate <= 0:
            logger.error("Invalid speaker audio sample rate=%s for speaker=%s", sample_rate, plan.speaker_id)
            raise ValueError("sample_rate must be positive")

        logger.info(
            "Rendering continuous speaker audio for speaker=%s ranges=%d sample_rate=%d total_duration=%s",
            plan.speaker_id,
            len(plan.ranges),
            sample_rate,
            plan.window_end - plan.window_start,
        )
        compiled = self._compile_speaker_plan(
            vocal_motor,
            plan,
            sample_rate=sample_rate,
            progress_callback=progress_callback,
        )
        emit_progress(
            progress_callback,
            task_id=_speaker_stage_task_id("solve-audio", plan.speaker_id),
            stage="solve-audio",
            percent=0.0,
            absolute=f"{plan.speaker_id} worker",
            detail="launching",
        )
        samples, diagnostics, wav_path = self._render_worker_payload(
            payload=compiled.payload,
            output_wav_path=output_wav_path,
            progress_callback=progress_callback,
            progress_detail=plan.speaker_id,
        )
        emit_progress(
            progress_callback,
            task_id=_speaker_stage_task_id("solve-audio", plan.speaker_id),
            stage="solve-audio",
            percent=100.0,
            absolute=f"{plan.speaker_id} worker",
            detail="completed",
        )

        range_renders: list[ChunkAudioRenderResult] = []
        total_finalize_steps = max(1, len(compiled.range_slices) + (1 if wav_path is not None else 0))
        completed_finalize_steps = 0
        emit_progress(
            progress_callback,
            task_id=_speaker_stage_task_id("finalize-audio", plan.speaker_id),
            stage="finalize-audio",
            percent=0.0,
            absolute=f"0/{total_finalize_steps} steps",
            detail=plan.speaker_id,
        )
        for range_slice in compiled.range_slices:
            render_range = range_slice.render_range
            range_samples = tuple(samples[range_slice.start_index:range_slice.end_index])
            range_renders.append(
                ChunkAudioRenderResult(
                    backend_name=self.name,
                    speaker_id=plan.speaker_id,
                    chunk_id=render_range.chunk_id or render_range.range_id,
                    start=render_range.start,
                    duration=render_range.duration,
                    sample_rate=sample_rate,
                    samples=range_samples,
                    clacks=_range_clack_events(render_range),
                    wav_path=None,
                    extra={
                        "diagnostics": diagnostics,
                        "range_id": render_range.range_id,
                        "range_kind": render_range.kind,
                        "range_annotations": render_range.annotations,
                    },
                )
            )
            completed_finalize_steps += 1
            emit_progress(
                progress_callback,
                task_id=_speaker_stage_task_id("finalize-audio", plan.speaker_id),
                stage="finalize-audio",
                percent=(100.0 * completed_finalize_steps / total_finalize_steps),
                absolute=f"{completed_finalize_steps}/{total_finalize_steps} steps",
                detail=f"{plan.speaker_id} {render_range.range_id}",
            )

        if wav_path is not None:
            _write_wav(samples, sample_rate, wav_path)
            completed_finalize_steps += 1
            emit_progress(
                progress_callback,
                task_id=_speaker_stage_task_id("finalize-audio", plan.speaker_id),
                stage="finalize-audio",
                percent=(100.0 * completed_finalize_steps / total_finalize_steps),
                absolute=f"{completed_finalize_steps}/{total_finalize_steps} steps",
                detail=f"{plan.speaker_id} speaker wav",
            )

        return SpeakerAudioRenderResult(
            backend_name=self.name,
            speaker_id=plan.speaker_id,
            start=plan.window_start,
            duration=plan.window_end - plan.window_start,
            sample_rate=sample_rate,
            samples=samples,
            clacks=tuple(
                sorted(
                    (
                        clack
                        for render_range in plan.ranges
                        for clack in _range_clack_events(render_range)
                    ),
                    key=lambda item: item.absolute_t,
                )
            ),
            chunks=tuple(range_renders),
            wav_path=wav_path,
            extra={
                "diagnostics": diagnostics,
                "worker_python": str(self.resolve_python_executable()),
                "worker_script": str(self.worker_script_path),
                "wiring_key": self.simulation_config.active_wiring,
                "breath_count": len(compiled.breaths),
            },
        )
