#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dsl_parser import build_cluster
from src.example_clusters import CLUSTERS
from src.layout_engine import layout_glyphs
from src.svg_renderer import render_svg


def _select_clusters(cluster_ids):
    if not cluster_ids:
        return CLUSTERS
    wanted = {cluster_id.upper() for cluster_id in cluster_ids}
    return [cluster for cluster in CLUSTERS if cluster["id"].upper() in wanted]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate Fithsavic single-cluster SVG examples."
    )
    parser.add_argument(
        "--out-dir",
        default=str(ROOT / "examples" / "clusters"),
        help="Output directory for generated SVG files.",
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        help="Optional list of cluster IDs to generate (example: --ids C1 C3 C9).",
    )
    args = parser.parse_args()

    selected = _select_clusters(args.ids)
    if not selected:
        print("No matching cluster IDs found.")
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for cluster_spec in selected:
        cluster = build_cluster(cluster_spec["id"], cluster_spec["radials"])
        svg = render_svg(layout_glyphs([cluster]))
        output_path = out_dir / f"{cluster_spec['id']}.svg"
        output_path.write_text(svg, encoding="utf-8")
        print(f"Wrote {output_path}")

    print(f"Generated {len(selected)} SVG file(s) in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

