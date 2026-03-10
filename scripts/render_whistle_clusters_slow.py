#!/usr/bin/env python3
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.audio_renderer import AudioRenderOptions, render_midi_to_wav, render_wav_to_mp3, write_score_to_midi
from src.score_format import ClackTimbre, FitherScore, GlobalParams, OnsetType, Speaker, Syllable, SyllableContour, Tune, Utterance, WhistleTimbre, Word, WidthClass

MOTION_PROTO_ROOTS = [
    "=",
    "′",
    "″",
    "‴",
    "⁗",
    "<",
    ">",
    "<′",
    ">′",
    "<″",
    ">″",
    "<‴",
    ">‴",
    "<⁗",
    ">⁗",
    "′>",
    "″>",
]


def _build_word(romanized: str) -> Word:
    from src.romanization_parser import parse_romanized_word

    parsed = parse_romanized_word(romanized)
    syllables = []
    for item in parsed["syllables"]:
        onset = OnsetType(item["onset"])
        contour = SyllableContour(item["contour"])
        width = WidthClass(int(item["widthLevel"]))
        # 500ms per syllable at 120 BPM (1 beat) with TPB=480.
        duration_ticks = 480
        whistle_offset = 0 if onset == OnsetType.NONE else 12
        syllables.append(
            Syllable(
                onset=onset,
                contour=contour,
                width=width,
                duration_ticks=duration_ticks,
                clack_offset_ticks=0,
                whistle_offset_ticks=whistle_offset,
            )
        )
    return Word(romanized=romanized, syllables=syllables)


def _cluster_score_from_motion_roots() -> FitherScore:
    speaker = Speaker(
        id="S1",
        name="ClusterVoice",
        channel=1,
        instrument="oboe",
        base_register_midi=72,
        whistle_timbre=WhistleTimbre(attack_ms=35, release_ms=90, vibrato_cents=7, vibrato_hz=5.0),
        clack_timbre=ClackTimbre(instrument="woodblock", hard_midi=76, soft_midi=77, gain_db=-8),
    )

    utterances = []
    cursor = 0
    intra_cluster_gap = 20
    inter_cluster_gap = 360  # ~375 ms at 120 BPM for clear separation
    for i, token in enumerate(MOTION_PROTO_ROOTS):
        word = _build_word(token)
        duration = sum(s.duration_ticks for s in word.syllables)
        if len(word.syllables) > 1:
            duration += (len(word.syllables) - 1) * intra_cluster_gap

        utterances.append(
            Utterance(
                id=f"cluster_{i + 1}",
                speaker="S1",
                start_tick=cursor,
                text=token,
                mood="cluster_demo",
                tune=Tune.from_dict(
                    {
                        "class": "T1",
                        "contour": "level",
                        "terminal": "low",
                        "range": "narrow",
                        "timing": "aligned",
                        "anchor_points": [{"pos": 0.0, "upper_midi": 82}, {"pos": 1.0, "upper_midi": 82}],
                        "mood_cluster": "⟦.⟧",
                    }
                ),
                words=[word],
                duration_ticks=duration,
            )
        )
        cursor += duration + inter_cluster_gap

    return FitherScore(
        global_params=GlobalParams(tempo_bpm=120, ticks_per_beat=480, concert_a_hz=440),
        speakers={"S1": speaker},
        utterances=utterances,
    )


def main() -> int:
    out_dir = ROOT / "generated" / "audio"
    score_json = out_dir / "motion_proto_roots_slow.score.json"
    midi_path = out_dir / "motion_proto_roots_slow.mid"
    wav_path = out_dir / "motion_proto_roots_slow.wav"
    mp3_path = out_dir / "motion_proto_roots_slow.mp3"
    out_dir.mkdir(parents=True, exist_ok=True)

    score = _cluster_score_from_motion_roots()
    score_json.write_text(score.to_json(indent=2), encoding="utf-8")
    print(f"Wrote {score_json}")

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
