from __future__ import annotations

from collections import OrderedDict
import sys
import time
from typing import TextIO

from src.progress import ProgressUpdate


class ProgressDisplay:
    def __init__(self, label: str, *, stream: TextIO | None = None) -> None:
        self.label = label
        self.stream = stream or sys.stdout
        self._isatty = hasattr(self.stream, "isatty") and self.stream.isatty()
        self._last_key: tuple[str, str, str] | None = None
        self._last_emit = 0.0
        self._active_lines: OrderedDict[str, str] = OrderedDict()
        self._rendered_line_count = 0

    def __call__(self, update: ProgressUpdate) -> None:
        line = self._format_line(update)
        now = time.monotonic()
        task_id = update.task_id or update.stage
        key = (task_id, update.absolute, update.detail)

        if self._isatty:
            self._active_lines[task_id] = line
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
        for line in self._active_lines.values():
            self.stream.write("\r\x1b[2K")
            self.stream.write(line)
            self.stream.write("\n")
        self.stream.flush()
        self._rendered_line_count = len(self._active_lines)
