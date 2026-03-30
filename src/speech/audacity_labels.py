from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from src.core.speech_models import ExplicitSubtitleGroup, Score
from src.logging_utils import get_logger


logger = get_logger(__name__)


def _line(start_s: float, end_s: float, label: str) -> str:
    return f"{start_s:.6f}\t{end_s:.6f}\t{label}"


def _romanization_group(chunk) -> ExplicitSubtitleGroup | None:
    for subtitle in chunk.subtitles:
        for block in subtitle.blocks:
            if isinstance(block, ExplicitSubtitleGroup) and block.name == "romanization":
                return block
    return None


def labels_from_score(
    score: Score,
    *,
    include_words: bool = True,
    include_syllables: bool = False,
    speaker_id: Optional[str] = None,
) -> str:
    del include_syllables
    logger.info(
        "Generating Audacity labels for %d chunks%s",
        len(score.chunks),
        f" speaker={speaker_id}" if speaker_id is not None else "",
    )
    lines: List[str] = []

    for chunk in score.chunks:
        if speaker_id is not None and chunk.speaker != speaker_id:
            logger.debug("Skipping chunk %s for non-target speaker %s", chunk.id, chunk.speaker)
            continue

        chunk_start = chunk.start
        chunk_end = chunk.start + chunk.duration
        lines.append(_line(chunk_start, chunk_end, f"{chunk.speaker} {chunk.id}"))

        if not include_words:
            continue

        group = _romanization_group(chunk)
        if group is None:
            logger.warning("Chunk %s has no romanization subtitle group; word labels omitted", chunk.id)
            continue

        for line_index, line in enumerate(group.lines):
            logger.debug("Labelling chunk %s line %d with %d tokens", chunk.id, line_index, len(line.token_spans))
            for word_index, span in enumerate(line.token_spans):
                start = chunk.start + line.time_indices[word_index]
                if word_index + 1 < len(line.time_indices):
                    end = chunk.start + line.time_indices[word_index + 1]
                else:
                    end = chunk_end
                token = line.text[span.start:span.end]
                lines.append(
                    _line(
                        start,
                        max(start, end),
                        f"{chunk.speaker} {chunk.id} w{word_index + 1} {token}",
                    )
                )

    return "\n".join(lines) + ("\n" if lines else "")


def write_audacity_labels(
    score: Score,
    path: str | Path,
    *,
    include_words: bool = True,
    include_syllables: bool = False,
    speaker_id: Optional[str] = None,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Writing Audacity labels to %s", out_path)
    out_path.write_text(
        labels_from_score(
            score,
            include_words=include_words,
            include_syllables=include_syllables,
            speaker_id=speaker_id,
        ),
        encoding="utf-8",
    )
    logger.debug("Audacity labels written to %s", out_path)
    return out_path
