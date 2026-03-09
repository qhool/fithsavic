#!/usr/bin/env python3
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dsl_parser import build_cluster
from src.example_clusters import CLUSTERS
from src.layout_engine import layout_clusters_columns
from src.svg_renderer import render_svg


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate a combined columnar cluster layout (bottom-to-top, right-to-left)."
    )
    parser.add_argument(
        "--columns",
        type=int,
        default=2,
        help="Number of columns in the combined layout.",
    )
    parser.add_argument(
        "--out",
        default=str(ROOT / "examples" / "clusters_2col.svg"),
        help="Output SVG file path.",
    )
    args = parser.parse_args()

    logical_clusters = [build_cluster(spec["id"], spec["radials"]) for spec in CLUSTERS]
    laid_out = layout_clusters_columns(logical_clusters, columns=args.columns)
    svg = render_svg(laid_out)

    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(svg, encoding="utf-8")
    print(f"Wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

