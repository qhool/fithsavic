from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.core.romanization import parse_dialogue, parse_romanization
from src.writing.layout import layout_glyphs
from src.writing.glyph_projection import (
    dialogue_ast_to_clusters,
    parse_dialogue_to_clusters,
    romanization_ast_to_clusters,
)
from src.writing.svg import render_svg


def test_romanization_ast_to_clusters_maps_syllables_to_radials():
    ast = parse_romanization("q<4>3= [[.]]")
    clusters = romanization_ast_to_clusters(ast, id_prefix="T")
    assert len(clusters) == 1
    cluster = clusters[0]
    assert cluster["id"] == "T1"
    assert len(cluster["radials"]) == 3

    r1, r2, r3 = cluster["radials"]
    assert r1["onset"]["onsetType"] == "soft"
    assert r1["curvature"] == "cw"
    assert r1["separationIndicator"] == 3

    assert r2["onset"]["onsetType"] == "none"
    assert r2["curvature"] == "ccw"
    assert r2["separationIndicator"] == 3

    assert r3["curvature"] == "straight"
    assert r3["separationIndicator"] == 0


def test_dialogue_ast_to_clusters_preserves_word_order():
    dialogue_ast = parse_dialogue("S1: k q\nS2: < q<′")
    clusters = dialogue_ast_to_clusters(dialogue_ast, id_prefix="D")
    assert [cluster["id"] for cluster in clusters] == ["D1_S1_1", "D1_S1_2", "D2_S2_1", "D2_S2_2"]


def test_parse_dialogue_to_clusters_can_render_svg():
    clusters = parse_dialogue_to_clusters("S1: k'' <′ q")
    laid_out = layout_glyphs(clusters)
    svg = render_svg(laid_out)
    assert "<svg" in svg
    assert "<circle" in svg
