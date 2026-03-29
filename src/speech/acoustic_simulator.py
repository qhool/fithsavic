from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from src.core.speech_models import VocalMotor
from src.speech.vocal_motor_compiler import GeneratedStubControlSource, write_stub_control_cpp


C_SOURCES_DIR = Path(__file__).resolve().parents[2] / "c_sources"


@dataclass(frozen=True)
class AcousticSimulatorBuild:
    build_dir: Path
    generated_source_path: Path
    executable_path: Path


@dataclass(frozen=True)
class AcousticRenderArtifacts(AcousticSimulatorBuild):
    wav_path: Path


def _cpp_compiler() -> str:
    for candidate in ("g++", "c++"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    raise FileNotFoundError("no C++ compiler found; expected g++ or c++")


def _compile_command(
    generated_source: GeneratedStubControlSource,
    executable_path: Path,
) -> list[str]:
    return [
        _cpp_compiler(),
        "-std=c++17",
        "-O2",
        "-I",
        str(C_SOURCES_DIR),
        str(C_SOURCES_DIR / "fsv_stub_simulator.cpp"),
        str(C_SOURCES_DIR / "fsv_stub_sim_main.cpp"),
        str(generated_source.source_path),
        "-o",
        str(executable_path),
    ]


def build_stub_simulator(
    vocal_motor: VocalMotor,
    build_dir: str | Path,
    *,
    executable_name: str = "fsv_stub_sim",
) -> AcousticSimulatorBuild:
    build_path = Path(build_dir)
    build_path.mkdir(parents=True, exist_ok=True)
    generated_source = write_stub_control_cpp(vocal_motor, build_path)
    executable_path = build_path / executable_name
    subprocess.run(
        _compile_command(generated_source, executable_path),
        check=True,
        capture_output=True,
        text=True,
    )
    return AcousticSimulatorBuild(
        build_dir=build_path,
        generated_source_path=generated_source.source_path,
        executable_path=executable_path,
    )


def render_vocal_motor_to_wav(
    vocal_motor: VocalMotor,
    wav_path: str | Path,
    *,
    build_dir: str | Path,
    sample_rate: int = 24000,
) -> AcousticRenderArtifacts:
    wav_output_path = Path(wav_path)
    wav_output_path.parent.mkdir(parents=True, exist_ok=True)
    build = build_stub_simulator(vocal_motor, build_dir)
    subprocess.run(
        [str(build.executable_path), str(wav_output_path), str(sample_rate)],
        check=True,
        capture_output=True,
        text=True,
    )
    return AcousticRenderArtifacts(
        build_dir=build.build_dir,
        generated_source_path=build.generated_source_path,
        executable_path=build.executable_path,
        wav_path=wav_output_path,
    )
