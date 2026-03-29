import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest

from src.writing.dsl import build_cluster
from src.writing.layout import (
    MAX_SWING_DEG,
    RADIAL_LENGTH,
    SLOT_ANGLES,
    layout_cluster,
    layout_clusters_columns,
    layout_glyphs,
)
from src.writing.svg import render_svg


CLUSTERS = json.loads(
    (Path(__file__).resolve().parents[1] / "fixtures" / "example_clusters.json").read_text(encoding="utf-8")
)

def test_layout_cluster_invariants():
    cluster = build_cluster("inv", CLUSTERS[0]["radials"])
    laid_out = layout_cluster(cluster)

    assert laid_out["type"] == "laidOutCluster"
    assert laid_out["anchor"]["radius"] > 0
    assert len(laid_out["radials"]) == 8

    for i, radial in enumerate(laid_out["radials"]):
        base_angle = SLOT_ANGLES[i]
        delta = ((radial["angleDeg"] - base_angle + 180.0) % 360.0) - 180.0
        assert math.isclose(delta, radial["swingDeg"], abs_tol=1e-6)
        assert abs(radial["swingDeg"]) <= MAX_SWING_DEG + 1e-6
        anchor = laid_out["anchor"]
        start_dist = math.hypot(radial["start"]["x"] - anchor["cx"], radial["start"]["y"] - anchor["cy"])
        end_dist = math.hypot(radial["end"]["x"] - anchor["cx"], radial["end"]["y"] - anchor["cy"])
        assert start_dist > anchor["radius"]
        assert end_dist > start_dist
        assert math.isclose(radial["length"], RADIAL_LENGTH)
        assert radial["separationIndicator"] in {0, 1, 2, 3}
        assert radial["onset"]["onsetType"] in {"none", "soft", "hard"}


def test_column_layout_directionality():
    logical = [build_cluster(spec["id"], spec["radials"]) for spec in CLUSTERS]
    laid_out = layout_clusters_columns(logical, columns=2)

    # C1..C5 should be in right column, bottom to top.
    right_x = laid_out[0]["anchor"]["cx"]
    assert all(item["anchor"]["cx"] == right_x for item in laid_out[:5])
    assert laid_out[0]["anchor"]["cy"] > laid_out[1]["anchor"]["cy"] > laid_out[2]["anchor"]["cy"]

    # Then column shifts left for C6..C9 and remains bottom-justified.
    left_x = laid_out[5]["anchor"]["cx"]
    assert left_x < right_x
    assert laid_out[5]["anchor"]["cy"] == laid_out[0]["anchor"]["cy"]


@pytest.mark.parametrize("cluster_spec", CLUSTERS, ids=[cluster["id"] for cluster in CLUSTERS])
def test_cluster_svg_output(cluster_spec, tmp_path: Path):
    cluster = build_cluster(cluster_spec["id"], cluster_spec["radials"])
    laid_out = layout_glyphs([cluster])
    svg = render_svg(laid_out)

    output_path = tmp_path / f"{cluster_spec['id']}.svg"
    output_path.write_text(svg, encoding="utf-8")

    assert output_path.exists()
    assert output_path.stat().st_size > 0

    svg_text = output_path.read_text(encoding="utf-8")
    assert "<svg" in svg_text
    assert "<circle" in svg_text
    assert svg_text.count("<path") >= len(cluster_spec["radials"])
