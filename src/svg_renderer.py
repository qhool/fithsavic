from typing import Any, Dict, List

import svgwrite


def _global_bounds(clusters: List[Dict[str, Any]], pad: float = 16.0) -> Dict[str, float]:
    min_x = min(cluster["bounds"]["x"] for cluster in clusters) - pad
    min_y = min(cluster["bounds"]["y"] for cluster in clusters) - pad
    max_x = max(cluster["bounds"]["x"] + cluster["bounds"]["width"] for cluster in clusters) + pad
    max_y = max(cluster["bounds"]["y"] + cluster["bounds"]["height"] for cluster in clusters) + pad
    return {"x": min_x, "y": min_y, "width": max_x - min_x, "height": max_y - min_y}


def _path_to_d(path: Dict[str, Any]) -> str:
    kind = path["kind"]
    data = path["data"]
    if kind == "line":
        start, end = data["start"], data["end"]
        return f"M {start['x']:.2f} {start['y']:.2f} L {end['x']:.2f} {end['y']:.2f}"
    if kind == "quad":
        start, control, end = data["start"], data["control"], data["end"]
        return (
            f"M {start['x']:.2f} {start['y']:.2f} "
            f"Q {control['x']:.2f} {control['y']:.2f} {end['x']:.2f} {end['y']:.2f}"
        )
    raise ValueError(f"Unsupported path kind: {kind}")


def _render_pathlike(dwg: svgwrite.Drawing, path: Dict[str, Any], stroke_width: float = 2.0) -> None:
    kind = path["kind"]
    data = path["data"]
    if kind in {"line", "quad"}:
        dwg.add(
            dwg.path(
                d=_path_to_d(path),
                fill="none",
                stroke="black",
                stroke_width=stroke_width,
                stroke_linecap="round",
                stroke_linejoin="round",
            )
        )
        return
    if kind == "polyline":
        points = [(p["x"], p["y"]) for p in data["points"]]
        dwg.add(
            dwg.polyline(
                points=points,
                fill="none",
                stroke="black",
                stroke_width=stroke_width,
                stroke_linecap="round",
                stroke_linejoin="round",
            )
        )
        return
    if kind == "polygon":
        points = [(p["x"], p["y"]) for p in data["points"]]
        dwg.add(dwg.polygon(points=points, fill="black", stroke="none"))
        return
    raise ValueError(f"Unsupported shape kind: {kind}")


def _render_cluster(dwg: svgwrite.Drawing, cluster: Dict[str, Any]) -> None:
    anchor = cluster["anchor"]
    dwg.add(
        dwg.circle(
            center=(anchor["cx"], anchor["cy"]),
            r=anchor["radius"],
            fill="black",
        )
    )

    for radial in cluster["radials"]:
        _render_pathlike(dwg, radial["path"], stroke_width=2.0)

        separation = radial.get("separation", {})
        if separation.get("path"):
            _render_pathlike(dwg, separation["path"], stroke_width=2.0)

        onset = radial["onset"]
        if onset["onsetType"] == "none" or not onset.get("path"):
            continue

        _render_pathlike(dwg, onset["path"], stroke_width=1.8)


def render_svg(glyphs):
    if not glyphs:
        return svgwrite.Drawing(size=(100, 100)).tostring()

    # Legacy scaffold path.
    if "symbol" in glyphs[0]:
        dwg = svgwrite.Drawing(size=(200, 100))
        for glyph in glyphs:
            dwg.add(
                dwg.text(
                    glyph["symbol"],
                    insert=(glyph["x"], glyph["y"] + 50),
                    font_size=40,
                )
            )
        return dwg.tostring()

    bounds = _global_bounds(glyphs)
    dwg = svgwrite.Drawing(size=(bounds["width"], bounds["height"]))
    dwg.viewbox(bounds["x"], bounds["y"], bounds["width"], bounds["height"])

    for cluster in glyphs:
        _render_cluster(dwg, cluster)

    return dwg.tostring()
