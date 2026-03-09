from typing import Dict, List

ClusterSpec = Dict[str, object]

CLUSTERS: List[ClusterSpec] = [
    {
        "id": "C1",
        "radials": [
            {"onset": "none", "curvature": "straight", "separationIndicator": 0},
            {"onset": "none", "curvature": "cw", "separationIndicator": 1},
            {"onset": "none", "curvature": "straight", "separationIndicator": 2},
            {"onset": "none", "curvature": "cw", "separationIndicator": 3},
            {"onset": "none", "curvature": "straight", "separationIndicator": 1},
            {"onset": "none", "curvature": "cw", "separationIndicator": 2},
            {"onset": "none", "curvature": "straight", "separationIndicator": 3},
            {"onset": "none", "curvature": "cw", "separationIndicator": 0},
        ],
    },
    {
        "id": "C2",
        "radials": [
            {"onset": "none", "curvature": "cw", "separationIndicator": 0},
            {"onset": "none", "curvature": "ccw", "separationIndicator": 1},
            {"onset": "none", "curvature": "cw", "separationIndicator": 2},
            {"onset": "none", "curvature": "ccw", "separationIndicator": 3},
            {"onset": "none", "curvature": "cw", "separationIndicator": 1},
            {"onset": "none", "curvature": "ccw", "separationIndicator": 2},
            {"onset": "none", "curvature": "cw", "separationIndicator": 3},
            {"onset": "none", "curvature": "ccw", "separationIndicator": 0},
        ],
    },
    {
        "id": "C3",
        "radials": [
            {"onset": "none", "curvature": "ccw", "separationIndicator": 0},
            {"onset": "soft", "curvature": "straight", "separationIndicator": 1},
            {"onset": "none", "curvature": "ccw", "separationIndicator": 2},
            {"onset": "soft", "curvature": "straight", "separationIndicator": 3},
            {"onset": "none", "curvature": "ccw", "separationIndicator": 1},
            {"onset": "soft", "curvature": "straight", "separationIndicator": 2},
            {"onset": "none", "curvature": "ccw", "separationIndicator": 3},
            {"onset": "soft", "curvature": "straight", "separationIndicator": 0},
        ],
    },
    {
        "id": "C4",
        "radials": [
            {"onset": "soft", "curvature": "straight", "separationIndicator": 0},
            {"onset": "soft", "curvature": "cw", "separationIndicator": 1},
            {"onset": "soft", "curvature": "straight", "separationIndicator": 2},
            {"onset": "soft", "curvature": "cw", "separationIndicator": 3},
            {"onset": "soft", "curvature": "straight", "separationIndicator": 1},
            {"onset": "soft", "curvature": "cw", "separationIndicator": 2},
            {"onset": "soft", "curvature": "straight", "separationIndicator": 3},
            {"onset": "soft", "curvature": "cw", "separationIndicator": 0},
        ],
    },
    {
        "id": "C5",
        "radials": [
            {"onset": "soft", "curvature": "cw", "separationIndicator": 0},
            {"onset": "soft", "curvature": "ccw", "separationIndicator": 1},
            {"onset": "soft", "curvature": "cw", "separationIndicator": 2},
            {"onset": "soft", "curvature": "ccw", "separationIndicator": 3},
            {"onset": "soft", "curvature": "cw", "separationIndicator": 1},
            {"onset": "soft", "curvature": "ccw", "separationIndicator": 2},
            {"onset": "soft", "curvature": "cw", "separationIndicator": 3},
            {"onset": "soft", "curvature": "ccw", "separationIndicator": 0},
        ],
    },
    {
        "id": "C6",
        "radials": [
            {"onset": "soft", "curvature": "ccw", "separationIndicator": 0},
            {"onset": "hard", "curvature": "straight", "separationIndicator": 1},
            {"onset": "soft", "curvature": "ccw", "separationIndicator": 2},
            {"onset": "hard", "curvature": "straight", "separationIndicator": 3},
            {"onset": "soft", "curvature": "ccw", "separationIndicator": 1},
            {"onset": "hard", "curvature": "straight", "separationIndicator": 2},
            {"onset": "soft", "curvature": "ccw", "separationIndicator": 3},
            {"onset": "hard", "curvature": "straight", "separationIndicator": 0},
        ],
    },
    {
        "id": "C7",
        "radials": [
            {"onset": "hard", "curvature": "straight", "separationIndicator": 0},
            {"onset": "hard", "curvature": "cw", "separationIndicator": 1},
            {"onset": "hard", "curvature": "straight", "separationIndicator": 2},
            {"onset": "hard", "curvature": "cw", "separationIndicator": 3},
            {"onset": "hard", "curvature": "straight", "separationIndicator": 1},
            {"onset": "hard", "curvature": "cw", "separationIndicator": 2},
            {"onset": "hard", "curvature": "straight", "separationIndicator": 3},
            {"onset": "hard", "curvature": "cw", "separationIndicator": 0},
        ],
    },
    {
        "id": "C8",
        "radials": [
            {"onset": "hard", "curvature": "cw", "separationIndicator": 0},
            {"onset": "hard", "curvature": "ccw", "separationIndicator": 1},
            {"onset": "hard", "curvature": "cw", "separationIndicator": 2},
            {"onset": "hard", "curvature": "ccw", "separationIndicator": 3},
            {"onset": "hard", "curvature": "cw", "separationIndicator": 1},
            {"onset": "hard", "curvature": "ccw", "separationIndicator": 2},
            {"onset": "hard", "curvature": "cw", "separationIndicator": 3},
            {"onset": "hard", "curvature": "ccw", "separationIndicator": 0},
        ],
    },
    {
        "id": "C9",
        "radials": [
            {"onset": "hard", "curvature": "ccw", "separationIndicator": 0},
            {"onset": "none", "curvature": "straight", "separationIndicator": 1},
            {"onset": "hard", "curvature": "ccw", "separationIndicator": 2},
            {"onset": "none", "curvature": "straight", "separationIndicator": 3},
            {"onset": "hard", "curvature": "ccw", "separationIndicator": 1},
            {"onset": "none", "curvature": "straight", "separationIndicator": 2},
            {"onset": "hard", "curvature": "ccw", "separationIndicator": 3},
            {"onset": "none", "curvature": "straight", "separationIndicator": 0},
        ],
    },
]

