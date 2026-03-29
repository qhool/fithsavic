import math
from typing import Any, Dict, List, Tuple

SLOT_ANGLES = [270.0, 330.0, 0.0, 30.0, 90.0, 150.0, 180.0, 210.0]

ANCHOR_RADIUS = 4.0
RADIAL_LENGTH = 28.0
SEPARATION_FRACTION = 0.60
STROKE_WIDTH = 2.0
SEPARATION_SIZE = RADIAL_LENGTH * 0.12
STEM_START_GAP = 3.0
STEM_ONSET_GAP = 1.6
MAX_SWING_DEG = 12.0
SWING_STEP_DEG = 1.0
MIN_ADJACENT_GAP = 7.0


def _polar_to_cartesian(cx: float, cy: float, radius: float, angle_deg: float) -> Dict[str, float]:
    theta = math.radians(angle_deg)
    return {"x": cx + radius * math.cos(theta), "y": cy - radius * math.sin(theta)}


def _normalize(dx: float, dy: float) -> Tuple[float, float]:
    mag = math.hypot(dx, dy)
    if mag == 0:
        return 0.0, 0.0
    return dx / mag, dy / mag


def _point_lerp(a: Dict[str, float], b: Dict[str, float], t: float) -> Dict[str, float]:
    return {"x": a["x"] + (b["x"] - a["x"]) * t, "y": a["y"] + (b["y"] - a["y"]) * t}


def _radial_path(start: Dict[str, float], end: Dict[str, float], curvature: str) -> Dict[str, Any]:
    if curvature == "straight":
        return {"kind": "line", "data": {"start": start, "end": end}}

    dx = end["x"] - start["x"]
    dy = end["y"] - start["y"]
    nx, ny = _normalize(dx, dy)
    length = math.hypot(dx, dy)

    if curvature == "cw":
        px, py = -ny, nx
    else:
        px, py = ny, -nx

    midpoint = _point_lerp(start, end, 0.5)
    bend = min(12.0, length * 0.22)
    control = {"x": midpoint["x"] + px * bend, "y": midpoint["y"] + py * bend}
    return {"kind": "quad", "data": {"start": start, "control": control, "end": end}}


def _path_point_and_tangent(path: Dict[str, Any], t: float) -> Tuple[Dict[str, float], Tuple[float, float]]:
    kind = path["kind"]
    data = path["data"]

    if kind == "line":
        start, end = data["start"], data["end"]
        point = _point_lerp(start, end, t)
        tangent = _normalize(end["x"] - start["x"], end["y"] - start["y"])
        return point, tangent

    if kind == "quad":
        p0, p1, p2 = data["start"], data["control"], data["end"]
        one_minus_t = 1.0 - t
        point = {
            "x": one_minus_t * one_minus_t * p0["x"] + 2.0 * one_minus_t * t * p1["x"] + t * t * p2["x"],
            "y": one_minus_t * one_minus_t * p0["y"] + 2.0 * one_minus_t * t * p1["y"] + t * t * p2["y"],
        }
        tangent = _normalize(
            2.0 * one_minus_t * (p1["x"] - p0["x"]) + 2.0 * t * (p2["x"] - p1["x"]),
            2.0 * one_minus_t * (p1["y"] - p0["y"]) + 2.0 * t * (p2["y"] - p1["y"]),
        )
        return point, tangent

    raise ValueError(f"Unsupported path kind: {kind}")


def _sample_path_points(path: Dict[str, Any], samples: int = 10) -> List[Dict[str, float]]:
    return [_path_point_and_tangent(path, i / samples)[0] for i in range(samples + 1)]


def _min_point_distance(a: List[Dict[str, float]], b: List[Dict[str, float]]) -> float:
    min_dist = float("inf")
    for p1 in a:
        for p2 in b:
            dist = math.hypot(p1["x"] - p2["x"], p1["y"] - p2["y"])
            if dist < min_dist:
                min_dist = dist
    return min_dist


def _normalize_angle_delta(delta: float) -> float:
    return ((delta + 180.0) % 360.0) - 180.0


def _sign(value: float) -> int:
    if value > 1e-9:
        return 1
    if value < -1e-9:
        return -1
    return 0


def _angle_from_center(cx: float, cy: float, point: Dict[str, float]) -> float:
    dx = point["x"] - cx
    dy = cy - point["y"]
    return math.degrees(math.atan2(dy, dx)) % 360.0


def _wedge_profile(
    path: Dict[str, Any], center_angle: float, cx: float, cy: float
) -> Dict[str, float]:
    """
    Estimate one-sided angular occupancy of a radial around its centerline.
    """
    points = _sample_path_points(path, samples=14)
    max_pos = 0.0
    max_neg = 0.0
    for point in points:
        sample_angle = _angle_from_center(cx, cy, point)
        delta = _normalize_angle_delta(sample_angle - center_angle)
        if delta > 0:
            max_pos = max(max_pos, delta)
        elif delta < 0:
            max_neg = min(max_neg, delta)

    if max_pos <= 0.05 and abs(max_neg) <= 0.05:
        return {"sideSign": 0.0, "extentDeg": 1.4}
    if max_pos >= abs(max_neg):
        return {"sideSign": 1.0, "extentDeg": max(1.8, max_pos)}
    return {"sideSign": -1.0, "extentDeg": max(1.8, abs(max_neg))}


def _pair_gap_target(
    prev_angle: float,
    curr_angle: float,
    prev_wedge: Dict[str, float],
    curr_wedge: Dict[str, float],
) -> Tuple[float, float]:
    """
    Adapt spacing to local curvature relation:
    `)(` inward-facing bends -> require more gap
    `()` outward-facing bends -> allow tighter packing
    """
    direction = _sign(_normalize_angle_delta(curr_angle - prev_angle)) or 1
    prev_side = int(prev_wedge["sideSign"])
    curr_side = int(curr_wedge["sideSign"])

    prev_toward = prev_side == direction
    curr_toward = curr_side == -direction
    inward_count = int(prev_toward) + int(curr_toward)

    prev_away = prev_side == -direction
    curr_away = curr_side == direction
    outward_count = int(prev_away) + int(curr_away)

    required_gap = MIN_ADJACENT_GAP + inward_count * 2.2 - outward_count * 1.8
    required_gap = max(3.2, required_gap)

    if outward_count == 2:
        target_gap = required_gap + 0.2
    elif inward_count == 2:
        target_gap = required_gap + 1.2
    else:
        target_gap = required_gap + 0.6
    return required_gap, target_gap


def _swing_candidates(max_swing: float, step: float) -> List[float]:
    candidates = [0.0]
    delta = step
    while delta <= max_swing + 1e-9:
        candidates.extend([delta, -delta])
        delta += step
    return candidates


def _resolve_swing_angles(
    radials: List[Dict[str, Any]], cx: float, cy: float, start_radius: float
) -> Tuple[List[float], List[float]]:
    """
    Applies limited angle swing to keep neighboring radials from touching.
    """
    if not radials:
        return [], []

    resolved_angles: List[float] = []
    swings: List[float] = []
    prev_samples: List[Dict[str, float]] = []
    prev_angle = 0.0
    prev_wedge: Dict[str, float] = {"sideSign": 0.0, "extentDeg": 1.4}
    candidates = _swing_candidates(MAX_SWING_DEG, SWING_STEP_DEG)

    for idx, radial in enumerate(radials):
        slot_angle = SLOT_ANGLES[idx % len(SLOT_ANGLES)]
        curvature = radial.get("curvature", "straight")
        best_angle = slot_angle
        best_swing = 0.0
        best_score = float("inf")

        for swing in candidates:
            angle = slot_angle + swing
            start = _polar_to_cartesian(cx, cy, start_radius, angle)
            tip = _polar_to_cartesian(cx, cy, start_radius + RADIAL_LENGTH, angle)
            path = _radial_path(start, tip, curvature)
            samples = _sample_path_points(path)
            wedge = _wedge_profile(path, angle, cx, cy)

            if idx == 0:
                best_angle = angle
                best_swing = swing
                best_score = 0.0
                break

            gap = _min_point_distance(prev_samples, samples)
            required_gap, target_gap = _pair_gap_target(prev_angle, angle, prev_wedge, wedge)

            if gap < required_gap:
                score = (required_gap - gap) * 20.0 + abs(swing) * 0.25
            else:
                score = abs(gap - target_gap) + abs(swing) * 0.2

            if score < best_score:
                best_score = score
                best_angle = angle
                best_swing = swing

        resolved_angles.append(best_angle)
        swings.append(best_swing)
        start = _polar_to_cartesian(cx, cy, start_radius, best_angle)
        tip = _polar_to_cartesian(cx, cy, start_radius + RADIAL_LENGTH, best_angle)
        best_path = _radial_path(start, tip, curvature)
        prev_samples = _sample_path_points(best_path)
        prev_angle = best_angle
        prev_wedge = _wedge_profile(best_path, best_angle, cx, cy)

    return resolved_angles, swings


def _bbox_from_points(points: List[Dict[str, float]], pad: float = 0.0) -> Dict[str, float]:
    min_x = min(point["x"] for point in points) - pad
    max_x = max(point["x"] for point in points) + pad
    min_y = min(point["y"] for point in points) - pad
    max_y = max(point["y"] for point in points) + pad
    return {"x": min_x, "y": min_y, "width": max_x - min_x, "height": max_y - min_y}


def _union_rects(rects: List[Dict[str, float]]) -> Dict[str, float]:
    min_x = min(rect["x"] for rect in rects)
    min_y = min(rect["y"] for rect in rects)
    max_x = max(rect["x"] + rect["width"] for rect in rects)
    max_y = max(rect["y"] + rect["height"] for rect in rects)
    return {"x": min_x, "y": min_y, "width": max_x - min_x, "height": max_y - min_y}


def _layout_separation(
    indicator: int, point: Dict[str, float], tangent: Tuple[float, float]
) -> Dict[str, Any]:
    separation = {"type": "laidOutSeparation", "separationIndicator": indicator}
    if indicator == 0:
        separation["path"] = None
        separation["bbox"] = None
        return separation

    ux, uy = tangent
    px, py = -uy, ux

    if indicator == 1:
        cross_len = STROKE_WIDTH * 1.3
        p1 = {"x": point["x"] + px * cross_len * 0.5, "y": point["y"] + py * cross_len * 0.5}
        p2 = {"x": point["x"] - px * cross_len * 0.5, "y": point["y"] - py * cross_len * 0.5}
        separation["path"] = {"kind": "line", "data": {"start": p1, "end": p2}}
        separation["bbox"] = _bbox_from_points([p1, p2], pad=1.0)
        return separation

    arm_forward = SEPARATION_SIZE * 0.55
    arm_lateral = SEPARATION_SIZE * 0.45
    apex_shift = SEPARATION_SIZE * 0.45

    if indicator == 2:
        apex = {"x": point["x"] - ux * apex_shift, "y": point["y"] - uy * apex_shift}
        arm1 = {
            "x": point["x"] + ux * arm_forward + px * arm_lateral,
            "y": point["y"] + uy * arm_forward + py * arm_lateral,
        }
        arm2 = {
            "x": point["x"] + ux * arm_forward - px * arm_lateral,
            "y": point["y"] + uy * arm_forward - py * arm_lateral,
        }
    else:
        apex = {"x": point["x"] + ux * apex_shift, "y": point["y"] + uy * apex_shift}
        arm1 = {
            "x": point["x"] - ux * arm_forward + px * arm_lateral,
            "y": point["y"] - uy * arm_forward + py * arm_lateral,
        }
        arm2 = {
            "x": point["x"] - ux * arm_forward - px * arm_lateral,
            "y": point["y"] - uy * arm_forward - py * arm_lateral,
        }

    separation["path"] = {"kind": "polyline", "data": {"points": [arm1, apex, arm2]}}
    separation["bbox"] = _bbox_from_points([arm1, apex, arm2], pad=0.8)
    return separation


def _layout_onset(
    onset_type: str, tip: Dict[str, float], tangent: Tuple[float, float]
) -> Dict[str, Any]:
    onset = {"type": "laidOutOnset", "onsetType": onset_type}
    if onset_type == "none":
        onset["path"] = None
        onset["bbox"] = None
        onset["depth"] = 0.0
        return onset

    ux, uy = tangent
    px, py = -uy, ux

    if onset_type == "soft":
        depth = 4.0
        center = {"x": tip["x"] - ux * (depth * 0.5), "y": tip["y"] - uy * (depth * 0.5)}
        tick_half = 3.4
        p1 = {"x": center["x"] + px * tick_half, "y": center["y"] + py * tick_half}
        p2 = {"x": center["x"] - px * tick_half, "y": center["y"] - py * tick_half}
        onset["path"] = {"kind": "line", "data": {"start": p1, "end": p2}}
        onset["bbox"] = _bbox_from_points([p1, p2], pad=1.0)
        onset["depth"] = depth
        return onset

    depth = 6.0
    base_center = {"x": tip["x"] - ux * depth, "y": tip["y"] - uy * depth}
    half_base = 3.6
    p1 = {"x": base_center["x"] + px * half_base, "y": base_center["y"] + py * half_base}
    p2 = {"x": base_center["x"] - px * half_base, "y": base_center["y"] - py * half_base}
    onset["path"] = {"kind": "polygon", "data": {"points": [p1, p2, tip]}}
    onset["bbox"] = _bbox_from_points([p1, p2, tip], pad=0.6)
    onset["depth"] = depth
    return onset


def layout_cluster(cluster: Dict[str, Any], cx: float = 0.0, cy: float = 0.0) -> Dict[str, Any]:
    if cluster.get("type") != "cluster":
        raise ValueError("Expected cluster node")

    anchor = {"type": "laidOutAnchor", "cx": cx, "cy": cy, "radius": ANCHOR_RADIUS}
    radials = cluster.get("radials", [])

    laid_out_radials = []
    radial_boxes = []
    start_radius = ANCHOR_RADIUS + STEM_START_GAP
    resolved_angles, swings = _resolve_swing_angles(radials, cx, cy, start_radius)

    for idx, radial in enumerate(radials):
        slot_index = idx % len(SLOT_ANGLES)
        angle_deg = resolved_angles[idx]

        curvature = radial.get("curvature", "straight")
        separation_indicator = radial.get("separationIndicator", 0)

        start = _polar_to_cartesian(cx, cy, start_radius, angle_deg)
        full_tip = _polar_to_cartesian(cx, cy, start_radius + RADIAL_LENGTH, angle_deg)
        full_path = _radial_path(start, full_tip, curvature)

        tip_point, tip_tangent = _path_point_and_tangent(full_path, 1.0)
        laid_out_onset = _layout_onset(radial.get("onset", {}).get("onsetType", "none"), tip_point, tip_tangent)

        stop_distance = 0.0
        if laid_out_onset["onsetType"] != "none":
            stop_distance = laid_out_onset["depth"] + STEM_ONSET_GAP
        stem_fraction = max(0.0, min(1.0, (RADIAL_LENGTH - stop_distance) / RADIAL_LENGTH))
        stem_end, _ = _path_point_and_tangent(full_path, stem_fraction)
        stem_path = _radial_path(start, stem_end, curvature)

        separation_point, separation_tangent = _path_point_and_tangent(full_path, SEPARATION_FRACTION)
        laid_out_separation = _layout_separation(
            separation_indicator, separation_point, separation_tangent
        )

        path_points = [start, stem_end]
        if stem_path["kind"] == "quad":
            path_points.append(stem_path["data"]["control"])

        rects = [_bbox_from_points(path_points, pad=1.5)]
        if laid_out_separation["bbox"]:
            rects.append(laid_out_separation["bbox"])
        if laid_out_onset["bbox"]:
            rects.append(laid_out_onset["bbox"])
        radial_box = _union_rects(rects)

        laid_out_radials.append(
            {
                "type": "laidOutRadial",
                "index": idx,
                "angleDeg": angle_deg % 360.0,
                "slotIndex": slot_index,
                "swingDeg": swings[idx],
                "start": start,
                "end": tip_point,
                "length": RADIAL_LENGTH,
                "curvature": curvature,
                "separationIndicator": separation_indicator,
                "path": stem_path,
                "separation": laid_out_separation,
                "onset": laid_out_onset,
                "bbox": radial_box,
            }
        )
        radial_boxes.append(radial_box)

    anchor_box = {
        "x": cx - ANCHOR_RADIUS,
        "y": cy - ANCHOR_RADIUS,
        "width": ANCHOR_RADIUS * 2,
        "height": ANCHOR_RADIUS * 2,
    }
    bounds = _union_rects([anchor_box] + radial_boxes) if radial_boxes else anchor_box

    return {
        "type": "laidOutCluster",
        "id": cluster.get("id"),
        "anchor": anchor,
        "radials": laid_out_radials,
        "bounds": bounds,
    }


def layout_glyphs(glyphs: List[Dict[str, Any]]):
    if not glyphs:
        return []

    if "symbol" in glyphs[0]:
        for i, glyph in enumerate(glyphs):
            glyph["x"] = i * 50
            glyph["y"] = 0
        return glyphs

    laid_out_clusters = []
    cluster_spacing = 180.0
    for i, cluster in enumerate(glyphs):
        laid_out_clusters.append(layout_cluster(cluster, cx=i * cluster_spacing, cy=0.0))
    return laid_out_clusters


def layout_clusters_columns(
    clusters: List[Dict[str, Any]],
    columns: int,
    row_gap: float = 22.0,
    col_gap: float = 28.0,
) -> List[Dict[str, Any]]:
    """
    Layout clusters bottom-to-top within each column and right-to-left across columns.
    """
    if not clusters:
        return []
    if columns <= 0:
        raise ValueError("columns must be > 0")

    probe_layouts = [layout_cluster(cluster, cx=0.0, cy=0.0) for cluster in clusters]
    max_width = max(item["bounds"]["width"] for item in probe_layouts)
    max_height = max(item["bounds"]["height"] for item in probe_layouts)

    rows_per_column = math.ceil(len(clusters) / columns)
    col_step = max_width + col_gap
    row_step = max_height + row_gap

    laid_out = []
    for index, cluster in enumerate(clusters):
        col_from_right = index // rows_per_column
        row_from_bottom = index % rows_per_column
        if col_from_right >= columns:
            raise ValueError("Too many clusters for requested column count")

        column_index = (columns - 1) - col_from_right
        cx = column_index * col_step
        cy = -row_from_bottom * row_step
        laid_out.append(layout_cluster(cluster, cx=cx, cy=cy))
    return laid_out
