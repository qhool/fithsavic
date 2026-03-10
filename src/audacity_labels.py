from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from src.score_format import FitherScore, Syllable, Word


def _sec_per_tick(score: FitherScore) -> float:
    return 60.0 / (score.global_params.tempo_bpm * score.global_params.ticks_per_beat)


def _line(start_s: float, end_s: float, label: str) -> str:
    return f"{start_s:.6f}\t{end_s:.6f}\t{label}"


def labels_from_score(
    score: FitherScore,
    *,
    include_words: bool = True,
    include_syllables: bool = False,
    speaker_id: Optional[str] = None,
) -> str:
    spt = _sec_per_tick(score)
    lines: List[str] = []

    for utterance in score.utterances:
        if speaker_id is not None and utterance.speaker != speaker_id:
            continue
        utt_start = utterance.start_tick
        utt_end = utterance.start_tick + utterance.duration_ticks
        lines.append(
            _line(
                utt_start * spt,
                utt_end * spt,
                f"{utterance.speaker} {utterance.id} {utterance.mood}",
            )
        )

        if not include_words and not include_syllables:
            continue

        total_syllable_ticks = sum(
            syllable.duration_ticks for word in utterance.words for syllable in word.syllables
        )
        gap_count = max(len(utterance.words) - 1, 0)
        inferred_word_gap = 0
        if gap_count > 0:
            inferred_word_gap = max(0, (utterance.duration_ticks - total_syllable_ticks) // gap_count)

        cursor = utterance.start_tick
        for word_index, word in enumerate(utterance.words):
            word_start = cursor
            word_duration = sum(s.duration_ticks for s in word.syllables)
            word_end = word_start + word_duration

            if include_words:
                lines.append(
                    _line(
                        word_start * spt,
                        word_end * spt,
                        f"{utterance.speaker} {utterance.id} w{word_index + 1} {word.romanized}",
                    )
                )

            if include_syllables:
                syll_cursor = word_start
                for syll_index, syllable in enumerate(word.syllables):
                    syll_end = syll_cursor + syllable.duration_ticks
                    lines.append(
                        _line(
                            syll_cursor * spt,
                            syll_end * spt,
                            _syllable_label(
                                utterance.speaker,
                                utterance.id,
                                word_index + 1,
                                syll_index + 1,
                                syllable,
                            ),
                        )
                    )
                    syll_cursor = syll_end

            cursor = word_end
            if word_index < len(utterance.words) - 1:
                cursor += inferred_word_gap

    return "\n".join(lines) + ("\n" if lines else "")


def _syllable_label(
    speaker: str, utterance_id: str, word_idx: int, syll_idx: int, syllable: Syllable
) -> str:
    return (
        f"{speaker} {utterance_id} w{word_idx}s{syll_idx} "
        f"onset={syllable.onset.value} contour={syllable.contour.value} width={int(syllable.width)}"
    )


def write_audacity_labels(
    score: FitherScore,
    path: str | Path,
    *,
    include_words: bool = True,
    include_syllables: bool = False,
    speaker_id: Optional[str] = None,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        labels_from_score(
            score,
            include_words=include_words,
            include_syllables=include_syllables,
            speaker_id=speaker_id,
        ),
        encoding="utf-8",
    )
    return out_path
