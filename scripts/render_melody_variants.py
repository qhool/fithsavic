#!/usr/bin/env python3
from pathlib import Path
import argparse
import sys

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
from src.melody_variants import MelodyRenderOptions, build_melody_variant_score
from src.tune_variation import TuneVariationProfile


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate a melody demo with constrained tune variants."
    )
    parser.add_argument("--out-dir", default=str(ROOT / "generated"), help="Output directory.")
    parser.add_argument("--name", default="melody_variants", help="Basename for generated files.")
    parser.add_argument("--variants", type=int, default=6, help="Number of total takes including the base tune.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic variants.")
    parser.add_argument("--tempo-bpm", type=float, default=96.0, help="Tempo for rendered score.")
    parser.add_argument("--ticks-per-beat", type=int, default=240, help="Ticks per beat.")
    parser.add_argument("--max-step-jump", type=int, default=5, help="Max per-step melodic jump in semitones.")
    parser.add_argument("--max-anchor-shift", type=int, default=2, help="Max anchor pitch jitter in semitones.")
    parser.add_argument("--max-time-shift", type=float, default=0.08, help="Max anchor time jitter.")
    parser.add_argument("--min-upper-midi", type=int, default=60, help="Lowest allowed tune pitch.")
    parser.add_argument("--max-upper-midi", type=int, default=96, help="Highest allowed tune pitch.")
    parser.add_argument(
        "--scale",
        default="0,2,4,5,7,9,11",
        help="Comma-separated pitch classes for the melodic scale, e.g. 0,2,3,5,7,8,10",
    )
    parser.add_argument("--soundfont", default="/usr/share/sounds/sf2/FluidR3_GM.sf2", help="Path to SoundFont.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.name

    profile = TuneVariationProfile(
        min_upper_midi=args.min_upper_midi,
        max_upper_midi=args.max_upper_midi,
        max_step_jump=args.max_step_jump,
        max_anchor_shift=args.max_anchor_shift,
        max_time_shift=args.max_time_shift,
    )
    scale_pitch_classes = [int(part.strip()) for part in args.scale.split(",") if part.strip()]
    render_options = MelodyRenderOptions(
        tempo_bpm=args.tempo_bpm,
        ticks_per_beat=args.ticks_per_beat,
        scale_pitch_classes=tuple(scale_pitch_classes),
    )
    score = build_melody_variant_score(
        profile,
        variant_count=args.variants,
        seed=args.seed,
        options=render_options,
    )

    score_path = out_dir / f"{stem}.score.json"
    midi_path = out_dir / f"{stem}.mid"
    wav_path = out_dir / f"{stem}.wav"
    mp3_path = out_dir / f"{stem}.mp3"
    labels_path = out_dir / f"{stem}.labels.txt"
    tracks_dir = out_dir / f"{stem}.tracks"

    score_path.write_text(score.to_json(indent=2), encoding="utf-8")
    print(f"Wrote {score_path}")

    write_score_to_midi(score, midi_path)
    print(f"Wrote {midi_path}")

    audio_options = AudioRenderOptions(soundfont_path=args.soundfont)
    render_midi_to_wav(midi_path, wav_path, audio_options)
    print(f"Wrote {wav_path}")
    render_wav_to_mp3(wav_path, mp3_path, audio_options)
    print(f"Wrote {mp3_path}")

    write_audacity_labels(score, labels_path, include_words=False, include_syllables=False)
    print(f"Wrote {labels_path}")

    write_score_tracks_to_wav(score, tracks_dir, audio_options)
    print(f"Wrote track WAVs in {tracks_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
