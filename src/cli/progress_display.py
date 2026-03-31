from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import sys
import time
from typing import TextIO

from src.progress import ProgressUpdate


@dataclass
class _TaskLine:
    line: str
    completed: bool
    active_order: int
    completed_order: int | None = None


class ProgressDisplay:
    def __init__(self, label: str, *, stream: TextIO | None = None) -> None:
        self.label = label
        self.stream = stream or sys.stdout
        self._isatty = hasattr(self.stream, "isatty") and self.stream.isatty()
        self._last_key: tuple[str, str, str] | None = None
        self._last_emit = 0.0
        self._active_lines: OrderedDict[str, _TaskLine] = OrderedDict()
        self._rendered_line_count = 0
        self._active_counter = 0
        self._completed_counter = 0

    def __call__(self, update: ProgressUpdate) -> None:
        line = self._format_line(update)
        now = time.monotonic()
        task_id = update.task_id or update.stage
        key = (task_id, update.absolute, update.detail)

        if self._isatty:
            self._active_counter += 1
            previous = self._active_lines.get(task_id)
            completed = update.percent >= 100.0
            completed_order = previous.completed_order if previous is not None else None
            if completed and completed_order is None:
                self._completed_counter += 1
                completed_order = self._completed_counter
            self._active_lines[task_id] = _TaskLine(
                line=line,
                completed=completed,
                active_order=self._active_counter,
                completed_order=completed_order,
            )
            self._redraw_tty()
            return

        if key == self._last_key and (now - self._last_emit) < 0.1 and update.percent < 100.0:
            return
        print(line, file=self.stream, flush=True)
        self._last_emit = now
        self._last_key = key

    def finish(self) -> None:
        if self._isatty and self._rendered_line_count:
            print(file=self.stream, flush=True)
        self._active_lines.clear()
        self._rendered_line_count = 0
        self._last_key = None
        self._last_emit = 0.0
        self._active_counter = 0
        self._completed_counter = 0

    def _format_line(self, update: ProgressUpdate) -> str:
        bar_width = 24
        filled = max(0, min(bar_width, int(round((update.percent / 100.0) * bar_width))))
        bar = ("#" * filled) + ("-" * (bar_width - filled))
        detail = f"  {update.detail}" if update.detail else ""
        return (
            f"{self.label:<18} {update.stage:<14} "
            f"[{bar}] {update.percent:6.1f}%  {update.absolute}{detail}"
        )

    def _redraw_tty(self) -> None:
        if self._rendered_line_count:
            self.stream.write(f"\x1b[{self._rendered_line_count}A")
        completed = [
            task.line
            for task in sorted(
                (task for task in self._active_lines.values() if task.completed),
                key=lambda item: (item.completed_order or 0, item.active_order),
            )
        ]
        active = [
            task.line
            for task in sorted(
                (task for task in self._active_lines.values() if not task.completed),
                key=lambda item: item.active_order,
            )
        ]
        for line in [*completed, *active]:
            self.stream.write("\r\x1b[2K")
            self.stream.write(line)
            self.stream.write("\n")
        self.stream.flush()
        self._rendered_line_count = len(completed) + len(active)
