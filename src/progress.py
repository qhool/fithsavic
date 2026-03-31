from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class ProgressUpdate:
    stage: str
    percent: float
    absolute: str
    detail: str = ""
    task_id: str | None = None


ProgressCallback = Callable[[ProgressUpdate], None]


def emit_progress(
    callback: ProgressCallback | None,
    *,
    task_id: str | None = None,
    stage: str,
    percent: float,
    absolute: str,
    detail: str = "",
) -> None:
    if callback is None:
        return
    callback(
        ProgressUpdate(
            task_id=task_id or stage,
            stage=stage,
            percent=max(0.0, min(100.0, float(percent))),
            absolute=absolute,
            detail=detail,
        )
    )
