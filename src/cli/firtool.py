#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.speech.renderer import (
    AudioRenderOptions,
    render_midi_to_wav,
    render_wav_to_mp3,
    write_score_to_midi,
    write_score_tracks_to_wav,
)
from src.speech.backends import FenicsxPythonBackend
from src.speech.audacity_labels import write_audacity_labels
from src.core.romanization import Dialogue, DialogueLine, parse_dialogue, parse_romanization
from src.core.speech_models import SpeakerFileRef, load_score_file
from src.pipeline.score_generation import generate_score_from_parsed_dialogue
from src.pipeline.score_to_vocal_motor import translate_score_to_vocal_motor
from src.progress import ProgressCallback, ProgressUpdate
from src.schemas.score import FitherScoreV2Data
from src.writing.dsl import parse_dsl
from src.writing.glyph_projection import dialogue_ast_to_clusters, romanization_ast_to_clusters
from src.writing.layout import layout_clusters_columns, layout_glyphs
from src.writing.svg import render_svg


def _resolve_inputs(raw_inputs: List[str], *, suffix: str | None = None) -> List[Path]:
    resolved: List[Path] = []
    for raw in raw_inputs:
        matches = [Path(path) for path in glob.glob(raw)]
        if matches:
            resolved.extend(matches)
            continue

        path = Path(raw)
        if path.exists():
            resolved.append(path)
            continue

        raise FileNotFoundError(f"Input file or pattern did not resolve: {raw}")

    seen = set()
    unique: List[Path] = []
    for path in resolved:
        if suffix is not None and path.suffix.lower() != suffix:
            raise ValueError(f"Only {suffix} inputs are supported: {path}")
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
    return unique


def _layout_from_metadata(
    metadata: Dict[str, Any] | None, clusters: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    if not metadata or not isinstance(metadata, dict):
        return layout_glyphs(clusters)

    writing_layout = metadata.get("writing_layout")
    if not isinstance(writing_layout, dict):
        return layout_glyphs(clusters)

    mode = str(writing_layout.get("mode", "linear")).lower()
    if mode == "columns":
        columns = int(writing_layout.get("columns", 2))
        return layout_clusters_columns(clusters, columns=columns)
    return layout_glyphs(clusters)


class _ProgressDisplay:
    def __init__(self, label: str, *, stream=None) -> None:
        self.label = label
        self.stream = stream or sys.stdout
        self._isatty = hasattr(self.stream, "isatty") and self.stream.isatty()
        self._last_render_len = 0
        self._last_key: tuple[str, str, str] | None = None
        self._last_emit = 0.0
        self._active_stage: str | None = None

    def __call__(self, update: ProgressUpdate) -> None:
        bar_width = 24
        filled = max(0, min(bar_width, int(round((update.percent / 100.0) * bar_width))))
        bar = ("#" * filled) + ("-" * (bar_width - filled))
        detail = f"  {update.detail}" if update.detail else ""
        line = (
            f"{self.label:<18} {update.stage:<12} "
            f"[{bar}] {update.percent:6.1f}%  {update.absolute}{detail}"
        )
        key = (update.stage, update.absolute, update.detail)
        now = time.monotonic()
        if self._isatty:
            if self._active_stage != update.stage and self._last_render_len:
                print(file=self.stream, flush=True)
                self._last_render_len = 0
            padded = line.ljust(max(self._last_render_len, len(line)))
            print(f"\r{padded}", end="", file=self.stream, flush=True)
            self._last_render_len = len(padded)
            self._active_stage = update.stage
        else:
            if key == self._last_key and (now - self._last_emit) < 0.1 and update.percent < 100.0:
                return
            print(line, file=self.stream, flush=True)
            self._last_emit = now
            self._last_key = key

    def finish(self) -> None:
        if self._isatty and self._last_render_len:
            print(file=self.stream, flush=True)
            self._last_render_len = 0
        self._active_stage = None


def _score_from_fir(input_path: Path, *, progress_callback: ProgressCallback | None = None):
    source = input_path.read_text(encoding="utf-8")
    metadata: Dict[str, Any] | None = None
    try:
        dialogue_ast = parse_dialogue(source, source_path=input_path)
        metadata = dialogue_ast.metadata
        score = generate_score_from_parsed_dialogue(dialogue_ast, progress_callback=progress_callback)
        clusters = dialogue_ast_to_clusters(dialogue_ast)
        return score, clusters, metadata
    except ValueError as exc:
        if source.lstrip().startswith("---"):
            raise ValueError(f"{input_path}: {exc}") from exc
        roman_ast = parse_romanization(source)
        dialogue_ast = Dialogue(
            metadata=metadata,
            lines=[
                DialogueLine(
                    raw=source.strip(),
                    speaker="S1",
                    direction=None,
                    utterance=roman_ast,
                )
            ],
            source_path=str(input_path),
        )
        score = generate_score_from_parsed_dialogue(dialogue_ast, progress_callback=progress_callback)
        clusters = romanization_ast_to_clusters(roman_ast)
        return score, clusters, metadata


def _relative_ref_to_same_file(
    ref_path: str,
    *,
    source_base_dir: Path,
    out_dir: Path,
) -> str:
    target_path = Path(ref_path)
    if not target_path.is_absolute():
        target_path = (source_base_dir / target_path).resolve()
    return os.path.relpath(target_path, start=out_dir.resolve())


def _dialogue_speaker_ref_path(
    metadata: Dict[str, Any] | None,
    *,
    source_base_dir: Path,
    out_dir: Path,
) -> str | None:
    if not isinstance(metadata, dict):
        return None
    speakers = metadata.get("speakers")
    if not isinstance(speakers, dict):
        return None

    if speakers.get("type") == "external_file" and isinstance(speakers.get("path"), str):
        return _relative_ref_to_same_file(
            speakers["path"],
            source_base_dir=source_base_dir,
            out_dir=out_dir,
        )

    resolved_targets: set[str] = set()
    for value in speakers.values():
        if not isinstance(value, dict) or not isinstance(value.get("path"), str):
            return None
        target_path = Path(value["path"])
        if not target_path.is_absolute():
            target_path = (source_base_dir / target_path).resolve()
        resolved_targets.add(str(target_path))

    if len(resolved_targets) != 1:
        return None
    return os.path.relpath(next(iter(resolved_targets)), start=out_dir.resolve())


def _schema_speaker_ref_path(
    speaker_defs: object,
    *,
    source_base_dir: Path,
    out_dir: Path,
) -> str | None:
    if isinstance(speaker_defs, SpeakerFileRef):
        return _relative_ref_to_same_file(
            speaker_defs.path,
            source_base_dir=source_base_dir,
            out_dir=out_dir,
        )
    return None


def _write_score_json(
    score,
    out_dir: Path,
    stem: str,
    *,
    embed_speakers: bool,
    speaker_ref_path: str | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    score_schema = score.to_schema()
    if not embed_speakers and speaker_ref_path is not None and isinstance(score_schema.speakers, dict):
        score_schema.speakers = SpeakerFileRef(path=speaker_ref_path)

    score_path = out_dir / f"{stem}.score.json"
    score_path.write_text(score_schema.to_json(indent=2), encoding="utf-8")
    print(f"Wrote {score_path}")
    return score_path


def _write_vocal_motor_json(
    vocal_motor,
    out_dir: Path,
    stem: str,
    *,
    embed_speakers: bool,
    speaker_ref_path: str | None = None,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    control_schema = vocal_motor.to_schema()
    if not embed_speakers and speaker_ref_path is not None and isinstance(control_schema.speakers, dict):
        control_schema.speakers = SpeakerFileRef(path=speaker_ref_path)

    output_path = out_dir / f"{stem}.vocal_motor.json"
    output_path.write_text(control_schema.model_dump_json(indent=2), encoding="utf-8")
    print(f"Wrote {output_path}")
    return output_path


def _write_score_svg(
    clusters: List[Dict[str, Any]],
    metadata: Dict[str, Any] | None,
    out_dir: Path,
    stem: str,
) -> Path:
    svg = render_svg(_layout_from_metadata(metadata, clusters))
    svg_path = out_dir / f"{stem}.svg"
    svg_path.write_text(svg, encoding="utf-8")
    print(f"Wrote {svg_path}")
    return svg_path


def _render_one_midi(
    score,
    clusters: List[Dict[str, Any]],
    metadata: Dict[str, Any] | None,
    stem: str,
    out_dir: Path,
    audio_options: AudioRenderOptions,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    midi_path = out_dir / f"{stem}.mid"
    wav_path = out_dir / f"{stem}.wav"
    mp3_path = out_dir / f"{stem}.mp3"
    labels_path = out_dir / f"{stem}.labels.txt"

    write_score_to_midi(score, midi_path)
    print(f"Wrote {midi_path}")

    render_midi_to_wav(midi_path, wav_path, audio_options)
    print(f"Wrote {wav_path}")

    render_wav_to_mp3(wav_path, mp3_path, audio_options)
    print(f"Wrote {mp3_path}")

    write_audacity_labels(score, labels_path, include_words=True, include_syllables=False)
    print(f"Wrote {labels_path}")

    tracks_dir = out_dir / f"{stem}.tracks"
    write_score_tracks_to_wav(score, tracks_dir, audio_options)
    print(f"Wrote track WAVs in {tracks_dir}")

    track_labels_dir = tracks_dir / "labels"
    for speaker_id in score.speakers.keys():
        for suffix in ("high", "low", "clack"):
            label_path = track_labels_dir / f"{speaker_id}.{suffix}.labels.txt"
            write_audacity_labels(
                score,
                label_path,
                include_words=True,
                include_syllables=False,
                speaker_id=speaker_id,
            )
    print(f"Wrote track labels in {track_labels_dir}")
    _write_score_svg(clusters, metadata, out_dir, stem)


def _render_one_fenicsx(
    score,
    vocal_motor,
    clusters: List[Dict[str, Any]],
    metadata: Dict[str, Any] | None,
    stem: str,
    out_dir: Path,
    audio_options: AudioRenderOptions,
    *,
    fenicsx_python: str | None = None,
    progress_callback: ProgressCallback | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_path = out_dir / f"{stem}.wav"
    mp3_path = out_dir / f"{stem}.mp3"
    labels_path = out_dir / f"{stem}.labels.txt"
    tracks_dir = out_dir / f"{stem}.tracks"

    backend = FenicsxPythonBackend(python_executable=fenicsx_python)
    rendered = backend.render_document_audio(
        vocal_motor,
        sample_rate=audio_options.sample_rate,
        output_wav_path=wav_path,
        output_parts_dir=tracks_dir,
        progress_callback=progress_callback,
    )
    print(f"Wrote {wav_path}")

    render_wav_to_mp3(wav_path, mp3_path, audio_options)
    print(f"Wrote {mp3_path}")

    write_audacity_labels(score, labels_path, include_words=True, include_syllables=False)
    print(f"Wrote {labels_path}")

    track_labels_dir = tracks_dir / "labels"
    track_labels_dir.mkdir(parents=True, exist_ok=True)
    for speaker_id, speaker_render in rendered.speakers.items():
        if speaker_render.wav_path is not None:
            print(f"Wrote {speaker_render.wav_path}")
        label_path = track_labels_dir / f"{speaker_id}.labels.txt"
        write_audacity_labels(
            score,
            label_path,
            include_words=True,
            include_syllables=False,
            speaker_id=speaker_id,
        )
    print(f"Wrote track labels in {track_labels_dir}")
    _write_score_svg(clusters, metadata, out_dir, stem)


def _render_writing_one(input_path: Path, out_dir: Path, *, columns: int | None = None) -> None:
    source = input_path.read_text(encoding="utf-8")
    stem = input_path.stem
    clusters = parse_dsl(source)
    laid_out = layout_clusters_columns(clusters, columns=columns) if columns else layout_glyphs(clusters)
    svg = render_svg(laid_out)

    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / f"{stem}.svg"
    svg_path.write_text(svg, encoding="utf-8")
    print(f"Wrote {svg_path}")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="firtool")
    subparsers = parser.add_subparsers(dest="command")

    render_parser = subparsers.add_parser(
        "render",
        help="Convert .fir romanization files into score/audio and writing SVG outputs.",
    )
    render_parser.add_argument("inputs", nargs="+", help="Input .fir file(s).")
    render_parser.add_argument(
        "--out-dir",
        default=str(ROOT / "generated"),
        help="Directory where outputs are written.",
    )
    render_parser.add_argument(
        "--backend",
        choices=("fenicsx-python", "midi"),
        default="fenicsx-python",
        help="Audio backend for the render command.",
    )
    render_parser.add_argument(
        "--soundfont",
        default="/usr/share/sounds/sf2/FluidR3_GM.sf2",
        help="Path to SoundFont file for FluidSynth (used only with --backend midi).",
    )
    render_parser.add_argument("--sample-rate", type=int, default=44100, help="WAV sample rate.")
    render_parser.add_argument("--mp3-quality", type=int, default=2, help="LAME VBR quality (lower is higher quality).")
    render_parser.add_argument(
        "--fenicsx-python",
        default=None,
        help="Explicit Python executable for the FEniCSx backend.",
    )
    render_parser.add_argument(
        "--embed-speakers",
        action="store_true",
        help="Inline speaker metadata into the written score JSON even when the input used a speaker reference.",
    )

    score_parser = subparsers.add_parser(
        "score",
        help="Generate score JSON and writing SVG outputs from .fir inputs.",
    )
    score_parser.add_argument("inputs", nargs="+", help="Input .fir file(s).")
    score_parser.add_argument(
        "--out-dir",
        default=str(ROOT / "generated"),
        help="Directory where outputs are written.",
    )
    score_parser.add_argument(
        "--embed-speakers",
        action="store_true",
        help="Inline speaker metadata into the written score JSON even when the input used a speaker reference.",
    )

    vocal_motor_parser = subparsers.add_parser(
        "vocal-motor",
        help="Generate vocal motor control JSON from .fir or .score.json inputs.",
    )
    vocal_motor_parser.add_argument("inputs", nargs="+", help="Input .fir or .score.json file(s).")
    vocal_motor_parser.add_argument(
        "--out-dir",
        default=str(ROOT / "generated"),
        help="Directory where outputs are written.",
    )
    vocal_motor_parser.add_argument(
        "--embed-speakers",
        action="store_true",
        help="Inline speaker metadata into the written vocal motor JSON even when the input used a speaker reference.",
    )

    writing_parser = subparsers.add_parser(
        "writing",
        help="Render writing-system SVG outputs from .dsl cluster files.",
    )
    writing_parser.add_argument("inputs", nargs="+", help="Input .dsl file(s).")
    writing_parser.add_argument(
        "--out-dir",
        default=str(ROOT / "generated"),
        help="Directory where outputs are written.",
    )
    writing_parser.add_argument(
        "--columns",
        type=int,
        default=None,
        help="Optional column count for column layout mode.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and not argv[0].startswith("-") and argv[0] not in {"render", "score", "vocal-motor", "writing"}:
        argv = ["render", *argv]

    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 1

    if args.command == "render":
        out_dir = Path(args.out_dir)
        audio_options = AudioRenderOptions(
            sample_rate=args.sample_rate,
            soundfont_path=args.soundfont,
            mp3_quality=args.mp3_quality,
        )
        for input_path in _resolve_inputs(args.inputs, suffix=".fir"):
            progress = _ProgressDisplay(input_path.stem)
            score, clusters, metadata = _score_from_fir(input_path, progress_callback=progress)
            speaker_ref_path = _dialogue_speaker_ref_path(
                metadata,
                source_base_dir=input_path.parent,
                out_dir=out_dir,
            )
            _write_score_json(
                score,
                out_dir,
                input_path.stem,
                embed_speakers=args.embed_speakers,
                speaker_ref_path=speaker_ref_path,
            )
            control = translate_score_to_vocal_motor(score, progress_callback=progress)
            _write_vocal_motor_json(
                control,
                out_dir,
                input_path.stem,
                embed_speakers=args.embed_speakers,
                speaker_ref_path=speaker_ref_path,
            )
            if args.backend == "midi":
                _render_one_midi(
                    score,
                    clusters,
                    metadata,
                    input_path.stem,
                    out_dir,
                    audio_options,
                )
            else:
                _render_one_fenicsx(
                    score,
                    control,
                    clusters,
                    metadata,
                    input_path.stem,
                    out_dir,
                    audio_options,
                    fenicsx_python=args.fenicsx_python,
                    progress_callback=progress,
                )
            progress.finish()
        return 0

    if args.command == "score":
        out_dir = Path(args.out_dir)
        for input_path in _resolve_inputs(args.inputs, suffix=".fir"):
            progress = _ProgressDisplay(input_path.stem)
            score, clusters, metadata = _score_from_fir(input_path, progress_callback=progress)
            _write_score_json(
                score,
                out_dir,
                input_path.stem,
                embed_speakers=args.embed_speakers,
                speaker_ref_path=_dialogue_speaker_ref_path(
                    metadata,
                    source_base_dir=input_path.parent,
                    out_dir=out_dir,
                ),
            )
            _write_score_svg(clusters, metadata, out_dir, input_path.stem)
            progress.finish()
        return 0

    if args.command == "vocal-motor":
        out_dir = Path(args.out_dir)
        inputs = _resolve_inputs(args.inputs)
        for input_path in inputs:
            speaker_ref_path: str | None = None
            progress = _ProgressDisplay(input_path.stem.removesuffix(".score.json"))
            if input_path.suffix.lower() == ".fir":
                score, _, metadata = _score_from_fir(input_path, progress_callback=progress)
                speaker_ref_path = _dialogue_speaker_ref_path(
                    metadata,
                    source_base_dir=input_path.parent,
                    out_dir=out_dir,
                )
            elif input_path.name.endswith(".score.json"):
                raw_score = FitherScoreV2Data.model_validate_json(input_path.read_text(encoding="utf-8"))
                score = load_score_file(input_path, resolve_speakers_ref=True)
                speaker_ref_path = _schema_speaker_ref_path(
                    raw_score.speakers,
                    source_base_dir=input_path.parent,
                    out_dir=out_dir,
                )
            else:
                raise ValueError(f"Only .fir or .score.json inputs are supported: {input_path}")

            control = translate_score_to_vocal_motor(score, progress_callback=progress)
            _write_vocal_motor_json(
                control,
                out_dir,
                input_path.name.removesuffix(".score.json").removesuffix(input_path.suffix),
                embed_speakers=args.embed_speakers,
                speaker_ref_path=speaker_ref_path,
            )
            progress.finish()
        return 0

    if args.command == "writing":
        out_dir = Path(args.out_dir)
        for input_path in _resolve_inputs(args.inputs, suffix=".dsl"):
            _render_writing_one(input_path, out_dir, columns=args.columns)
        return 0

    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
