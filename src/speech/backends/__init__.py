"""Backend interfaces and implementations for speech rendering/simulation."""

from __future__ import annotations

from importlib import import_module
from typing import Any


__all__ = [
    "ChunkAudioRenderResult",
    "ChunkRenderResult",
    "ClackRenderEvent",
    "DocumentAudioRenderResult",
    "DocumentRenderResult",
    "FenicsxPythonBackend",
    "RespirationDirective",
    "SpeakerRenderPlan",
    "SpeakerRenderRange",
    "SpeakerAudioRenderResult",
    "SpeakerRenderResult",
    "SpeechBackend",
]


def __getattr__(name: str) -> Any:
    if name == "FenicsxPythonBackend":
        return getattr(import_module("src.speech.backends.fenicsx_python"), name)
    if name in {
        "ChunkAudioRenderResult",
        "ChunkRenderResult",
        "ClackRenderEvent",
        "DocumentAudioRenderResult",
        "DocumentRenderResult",
        "RespirationDirective",
        "SpeakerRenderPlan",
        "SpeakerRenderRange",
        "SpeakerAudioRenderResult",
        "SpeakerRenderResult",
        "SpeechBackend",
    }:
        return getattr(import_module("src.speech.backends.base"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
