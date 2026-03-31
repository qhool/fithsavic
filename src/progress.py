from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class ProgressUpdate:
    stage: str
    percent: float
    absolute: str
    detail: str = ""


ProgressCallback = Callable[[ProgressUpdate], None]


def emit_progress(
    callback: ProgressCallback | None,
    *,
    stage: str,
    percent: float,
    absolute: str,
    detail: str = "",
) -> None:
    if callback is None:
        return
    callback(
        ProgressUpdate(
            stage=stage,
            percent=max(0.0, min(100.0, float(percent))),
            absolute=absolute,
            detail=detail,
        )
    )
