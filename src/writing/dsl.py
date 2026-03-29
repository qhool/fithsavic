import json
from typing import Any, Dict, List

from src.core.speech_models import cluster_specs_from_data


def build_cluster(cluster_id: str, radials: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Builds a logical cluster AST from compact radial specs."""
    cluster = cluster_specs_from_data([{"id": cluster_id, "radials": radials}])[0]
    return cluster.to_logical_cluster()


def _parse_json_clusters(dsl_text: str) -> List[Dict[str, Any]]:
    data = json.loads(dsl_text)
    return [cluster.to_logical_cluster() for cluster in cluster_specs_from_data(data)]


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
