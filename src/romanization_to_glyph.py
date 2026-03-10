from __future__ import annotations

from typing import Any, Dict, List

from src.dsl_parser import build_cluster
from src.romanization_parser import parse_dialogue, parse_romanization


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


def _syllable_to_radial_spec(syllable_ast: Dict[str, Any]) -> Dict[str, Any]:
    contour = str(syllable_ast.get("contour", "parallel"))
    if contour not in _CURVATURE_BY_CONTOUR:
        raise ValueError(f"Unsupported syllable contour: {contour}")

    onset = str(syllable_ast.get("onset", "none"))
    width_level = int(syllable_ast.get("widthLevel", 0))
    return {
        "onset": onset,
        "curvature": _CURVATURE_BY_CONTOUR[contour],
        "separationIndicator": _width_level_to_separation_indicator(width_level),
    }


def word_ast_to_cluster(word_ast: Dict[str, Any], cluster_id: str) -> Dict[str, Any]:
    syllables = word_ast.get("syllables", [])
    if not isinstance(syllables, list):
        raise ValueError("word_ast.syllables must be a list")
    radials = [_syllable_to_radial_spec(syllable) for syllable in syllables]
    return build_cluster(cluster_id, radials)


def romanization_ast_to_clusters(ast: Dict[str, Any], id_prefix: str = "W") -> List[Dict[str, Any]]:
    words = ast.get("words", [])
    if not isinstance(words, list):
        raise ValueError("romanization AST 'words' must be a list")
    return [word_ast_to_cluster(word_ast, f"{id_prefix}{i + 1}") for i, word_ast in enumerate(words)]


def dialogue_ast_to_clusters(ast: Dict[str, Any], id_prefix: str = "L") -> List[Dict[str, Any]]:
    lines = ast.get("lines", [])
    if not isinstance(lines, list):
        raise ValueError("dialogue AST 'lines' must be a list")

    clusters: List[Dict[str, Any]] = []
    for line_index, line in enumerate(lines):
        speaker = str(line.get("speaker", "S"))
        utterance = line.get("utterance", {})
        words = utterance.get("words", [])
        if not isinstance(words, list):
            raise ValueError("dialogue line utterance.words must be a list")
        for word_index, word_ast in enumerate(words):
            cluster_id = f"{id_prefix}{line_index + 1}_{speaker}_{word_index + 1}"
            clusters.append(word_ast_to_cluster(word_ast, cluster_id))
    return clusters


def parse_romanization_to_clusters(text: str, id_prefix: str = "W") -> List[Dict[str, Any]]:
    return romanization_ast_to_clusters(parse_romanization(text), id_prefix=id_prefix)


def parse_dialogue_to_clusters(text: str, id_prefix: str = "L") -> List[Dict[str, Any]]:
    return dialogue_ast_to_clusters(parse_dialogue(text), id_prefix=id_prefix)

