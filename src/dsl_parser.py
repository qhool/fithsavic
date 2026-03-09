import json
from typing import Any, Dict, List

VALID_ONSETS = {"none", "soft", "hard"}
VALID_CURVATURES = {"straight", "cw", "ccw"}
VALID_SEPARATION_INDICATORS = {0, 1, 2, 3}


def build_cluster(cluster_id: str, radials: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Builds a logical cluster AST from compact radial specs."""
    normalized_radials = []
    for idx, radial in enumerate(radials):
        onset = radial.get("onset", "none")
        curvature = radial.get("curvature", "straight")
        separation_indicator = radial.get("separationIndicator")
        if separation_indicator is None and radial.get("lengthClass") is not None:
            # Temporary compatibility for old fixtures.
            separation_indicator = radial["lengthClass"] - 1

        if onset not in VALID_ONSETS:
            raise ValueError(f"Invalid onset at radial {idx}: {onset}")
        if curvature not in VALID_CURVATURES:
            raise ValueError(f"Invalid curvature at radial {idx}: {curvature}")
        if separation_indicator not in VALID_SEPARATION_INDICATORS:
            raise ValueError(
                f"Invalid separationIndicator at radial {idx}: {separation_indicator}"
            )

        normalized_radials.append(
            {
                "type": "radial",
                "onset": {"type": "onset", "onsetType": onset},
                "curvature": curvature,
                "separationIndicator": separation_indicator,
            }
        )

    return {
        "type": "cluster",
        "id": cluster_id,
        "anchor": {"type": "anchor", "shape": "dot"},
        "radials": normalized_radials,
    }


def _parse_json_clusters(dsl_text: str) -> List[Dict[str, Any]]:
    data = json.loads(dsl_text)
    if isinstance(data, dict):
        cluster_defs = data.get("clusters", [])
    elif isinstance(data, list):
        cluster_defs = data
    else:
        raise ValueError("JSON DSL must be an object or list")

    parsed = []
    for i, cluster in enumerate(cluster_defs):
        cluster_id = cluster.get("id", f"cluster_{i + 1}")
        parsed.append(build_cluster(cluster_id, cluster.get("radials", [])))
    return parsed


def parse_dsl(dsl_text: str):
    """Parses JSON cluster DSL. Falls back to legacy tokenized glyphs."""
    cleaned = dsl_text.strip()
    if not cleaned:
        return []

    try:
        return _parse_json_clusters(cleaned)
    except (json.JSONDecodeError, ValueError):
        # Legacy fallback used by the initial scaffold.
        return [
            {"symbol": symbol, "x": index * 50, "y": 0}
            for index, symbol in enumerate(cleaned.split())
        ]
