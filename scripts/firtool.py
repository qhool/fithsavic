#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audio_renderer import (
    AudioRenderOptions,
    render_midi_to_wav,
    render_wav_to_mp3,
    write_score_to_midi,
    write_score_tracks_to_wav,
)
from src.audacity_labels import write_audacity_labels
from src.dsl_parser import parse_dsl
from src.layout_engine import layout_clusters_columns, layout_glyphs
from src.romanization_parser import parse_dialogue, parse_romanization
from src.romanization_to_glyph import dialogue_ast_to_clusters, romanization_ast_to_clusters
from src.score_generator import generate_score_from_parsed_dialogue
from src.svg_renderer import render_svg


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


def _convert_one(input_path: Path, out_dir: Path, audio_options: AudioRenderOptions) -> None:
    source = input_path.read_text(encoding="utf-8")
    stem = input_path.stem

    metadata: Dict[str, Any] | None = None
    try:
        dialogue_ast = parse_dialogue(source)
        metadata = dialogue_ast.get("metadata")
        score = generate_score_from_parsed_dialogue(dialogue_ast)
        clusters = dialogue_ast_to_clusters(dialogue_ast)
    except ValueError as exc:
        if source.lstrip().startswith("---"):
            raise ValueError(f"{input_path}: {exc}") from exc
        roman_ast = parse_romanization(source)
        dialogue_ast = {
            "type": "dialogue",
            "metadata": metadata,
            "lines": [
                {
                    "type": "dialogueLine",
                    "raw": source.strip(),
                    "speaker": "S1",
                    "direction": None,
                    "utterance": roman_ast,
                }
            ],
        }
        score = generate_score_from_parsed_dialogue(dialogue_ast)
        clusters = romanization_ast_to_clusters(roman_ast)

    out_dir.mkdir(parents=True, exist_ok=True)
    score_path = out_dir / f"{stem}.score.json"
    midi_path = out_dir / f"{stem}.mid"
    wav_path = out_dir / f"{stem}.wav"
    mp3_path = out_dir / f"{stem}.mp3"
    labels_path = out_dir / f"{stem}.labels.txt"
    svg_path = out_dir / f"{stem}.svg"

    score_path.write_text(score.to_json(indent=2), encoding="utf-8")
    print(f"Wrote {score_path}")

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

    svg = render_svg(_layout_from_metadata(metadata, clusters))
    svg_path.write_text(svg, encoding="utf-8")
    print(f"Wrote {svg_path}")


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
        "--soundfont",
        default="/usr/share/sounds/sf2/FluidR3_GM.sf2",
        help="Path to SoundFont file for FluidSynth.",
    )
    render_parser.add_argument("--sample-rate", type=int, default=44100, help="WAV sample rate.")
    render_parser.add_argument("--mp3-quality", type=int, default=2, help="LAME VBR quality (lower is higher quality).")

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
    if argv and not argv[0].startswith("-") and argv[0] not in {"render", "writing"}:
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
            _convert_one(input_path, out_dir, audio_options)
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
