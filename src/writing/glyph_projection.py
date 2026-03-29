from __future__ import annotations

from typing import Any

from src.core.romanization import (
    Dialogue,
    RomanizedText,
    Syllable,
    Word,
    parse_dialogue,
    parse_romanization,
)
from src.writing.dsl import build_cluster


_CURVATURE_BY_CONTOUR = {
    "parallel": "straight",
    "converging": "cw",
    "diverging": "ccw",
}


def _width_level_to_separation_indicator(width_level: int) -> int:
    if width_level < 0:
        raise ValueError(f"Invalid widthLevel: {width_level}")
    # Glyph separation has 4 tiers (0..3). Romanization may expose 0..4.
    return min(3, width_level)


def _syllable_to_radial_spec(syllable: Syllable) -> dict[str, Any]:
    contour = syllable.contour
    if contour not in _CURVATURE_BY_CONTOUR:
        raise ValueError(f"Unsupported syllable contour: {contour}")

    onset = syllable.onset
    width_level = syllable.width_level
    return {
        "onset": onset,
        "curvature": _CURVATURE_BY_CONTOUR[contour],
        "separationIndicator": _width_level_to_separation_indicator(width_level),
    }


def word_ast_to_cluster(word: Word, cluster_id: str) -> dict[str, Any]:
    radials = [_syllable_to_radial_spec(syllable) for syllable in word.syllables]
    return build_cluster(cluster_id, radials)


def romanization_ast_to_clusters(ast: RomanizedText, id_prefix: str = "W") -> list[dict[str, Any]]:
    return [word_ast_to_cluster(word, f"{id_prefix}{i + 1}") for i, word in enumerate(ast.words)]


def dialogue_ast_to_clusters(ast: Dialogue, id_prefix: str = "L") -> list[dict[str, Any]]:
    clusters: list[dict[str, Any]] = []
    for line_index, line in enumerate(ast.lines):
        speaker = line.speaker
        for word_index, word in enumerate(line.utterance.words):
            cluster_id = f"{id_prefix}{line_index + 1}_{speaker}_{word_index + 1}"
            clusters.append(word_ast_to_cluster(word, cluster_id))
    return clusters


def parse_romanization_to_clusters(text: str, id_prefix: str = "W") -> List[Dict[str, Any]]:
    return romanization_ast_to_clusters(parse_romanization(text), id_prefix=id_prefix)


def parse_dialogue_to_clusters(text: str, id_prefix: str = "L") -> List[Dict[str, Any]]:
    return dialogue_ast_to_clusters(parse_dialogue(text), id_prefix=id_prefix)
