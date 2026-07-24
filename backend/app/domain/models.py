"""
Domain layer: pure data structures with no dependency on FastAPI,
torch, or any infrastructure. This is the vocabulary the rest of the
application is built on.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum


class DeviceType(str, Enum):
    CUDA = "cuda"
    CPU = "cpu"


class WSEventType(str, Enum):
    """All outbound WebSocket message kinds. Kept as an explicit enum so
    the frontend and backend protocol can never silently drift apart.
    """

    READY = "ready"                    # session initialized, model warm
    PARTIAL_TRANSCRIPT = "partial"      # unstable, in-progress transcript
    FINAL_TRANSCRIPT = "final"          # stabilized segment, appended permanently
    VAD_STATUS = "vad_status"           # speech / silence state changes
    CHUNK_ACK = "chunk_ack"             # server finished processing one audio chunk (diagnostics)
    ERROR = "error"
    PONG = "pong"
    INFO = "info"


@dataclass(slots=True)
class TranscriptSegment:
    text: str
    start_ms: float
    end_ms: float
    is_final: bool
    confidence: float = 0.0
    segment_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    created_at: float = field(default_factory=time.time)


@dataclass(slots=True)
class VADResult:
    is_speech: bool
    probability: float


@dataclass(slots=True)
class TranscriptionResult:
    text: str
    segments: list[TranscriptSegment]
    language: str
    duration_seconds: float
    device_used: str


class PipelineError(Exception):
    """Base class for expected, user-facing pipeline errors (as opposed to
    unexpected bugs). Handlers catch this specifically to send clean
    error events to the client instead of leaking stack traces.
    """


class ModelNotReadyError(PipelineError):
    pass


class UnsupportedAudioFormatError(PipelineError):
    pass


class AudioDecodeError(PipelineError):
    pass
