#!/usr/bin/env python3
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audio_renderer import AudioRenderOptions, render_midi_to_wav, render_wav_to_mp3, write_score_to_midi
from src.score_generator import generate_score_from_dialogue_text


def main() -> int:
    dialogue_path = ROOT / "examples" / "sample_dialogue.txt"
    out_dir = ROOT / "generated" / "audio"
    score_json_path = out_dir / "sample_dialogue.score.json"
    midi_path = out_dir / "sample_dialogue.mid"
    wav_path = out_dir / "sample_dialogue.wav"
    mp3_path = out_dir / "sample_dialogue.mp3"
    out_dir.mkdir(parents=True, exist_ok=True)

    dialogue = dialogue_path.read_text(encoding="utf-8")
    score = generate_score_from_dialogue_text(dialogue)
    score_json_path.write_text(score.to_json(indent=2), encoding="utf-8")
    print(f"Wrote {score_json_path}")

    write_score_to_midi(score, midi_path)
    print(f"Wrote {midi_path}")

    options = AudioRenderOptions()
    render_midi_to_wav(midi_path, wav_path, options)
    print(f"Wrote {wav_path}")

    render_wav_to_mp3(wav_path, mp3_path, options)
    print(f"Wrote {mp3_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
