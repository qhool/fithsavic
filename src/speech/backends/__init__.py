"""Backend interfaces and implementations for speech rendering/simulation."""

from src.speech.backends.base import (
    ChunkAudioRenderResult,
    ChunkRenderResult,
    ClackRenderEvent,
    DocumentAudioRenderResult,
    DocumentRenderResult,
    SpeakerAudioRenderResult,
    SpeakerRenderResult,
    SpeechBackend,
)
from src.speech.backends.fenicsx_python import FenicsxPythonBackend

__all__ = [
    "ChunkRenderResult",
    "ClackRenderEvent",
    "ChunkAudioRenderResult",
    "DocumentAudioRenderResult",
    "DocumentRenderResult",
    "FenicsxPythonBackend",
    "SpeakerAudioRenderResult",
    "SpeakerRenderResult",
    "SpeechBackend",
]
