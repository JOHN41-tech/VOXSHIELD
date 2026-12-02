"""Machine-readable streaming contracts with no raw-audio serialization."""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np


class StreamState(StrEnum):
    CREATED = "CREATED"
    INITIALIZING = "INITIALIZING"
    ACTIVE = "ACTIVE"
    PAUSED = "PAUSED"
    DEGRADED = "DEGRADED"
    STOPPING = "STOPPING"
    STOPPED = "STOPPED"
    FAILED = "FAILED"


class EventType(StrEnum):
    STREAM_STARTED = "STREAM_STARTED"
    STREAM_STOPPED = "STREAM_STOPPED"
    AUDIO_CHUNK_RECEIVED = "AUDIO_CHUNK_RECEIVED"
    AUDIO_GAP_DETECTED = "AUDIO_GAP_DETECTED"
    BUFFER_OVERFLOW = "BUFFER_OVERFLOW"
    SPEECH_STARTED = "SPEECH_STARTED"
    SPEECH_ENDED = "SPEECH_ENDED"
    ANALYSIS_WINDOW_CREATED = "ANALYSIS_WINDOW_CREATED"
    ANALYSIS_STARTED = "ANALYSIS_STARTED"
    ANALYSIS_COMPLETED = "ANALYSIS_COMPLETED"
    ANALYSIS_INCONCLUSIVE = "ANALYSIS_INCONCLUSIVE"
    ANALYSIS_FAILED = "ANALYSIS_FAILED"
    WINDOW_DROPPED = "WINDOW_DROPPED"
    STREAM_DEGRADED = "STREAM_DEGRADED"


class ServiceStatus(StrEnum):
    PENDING = "PENDING"
    COMPLETED = "COMPLETED"
    INCONCLUSIVE = "INCONCLUSIVE"
    UNAVAILABLE = "UNAVAILABLE"
    FAILED = "FAILED"


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("timestamps and durations must be finite")
    return value


@dataclass(frozen=True, slots=True)
class AudioChunk:
    stream_id: str
    sequence_number: int
    timestamp_monotonic: float
    sample_rate_hz: int
    channels: int
    audio_data: np.ndarray
    duration_seconds: float
    timestamp_wall: float | None = None

    def __post_init__(self) -> None:
        if not self.stream_id.strip():
            raise ValueError("stream_id must not be empty")
        if self.sequence_number < 0:
            raise ValueError("sequence_number must be non-negative")
        if self.sample_rate_hz <= 0 or self.channels <= 0:
            raise ValueError("sample rate and channels must be positive")
        _finite(self.timestamp_monotonic)
        _finite(self.duration_seconds)
        if self.duration_seconds <= 0.0:
            raise ValueError("duration_seconds must be positive")
        data = np.asarray(self.audio_data)
        if data.ndim not in (1, 2) or data.size == 0:
            raise ValueError("audio_data must be a non-empty 1-D or 2-D array")
        if not np.issubdtype(data.dtype, np.number) or not np.isfinite(data).all():
            raise ValueError("audio_data must contain finite numeric samples")
        if data.ndim == 2 and data.shape[1] != self.channels:
            raise ValueError("audio_data channel dimension does not match channels")
        expected = data.shape[0] / self.sample_rate_hz
        if not math.isclose(
            self.duration_seconds, expected, rel_tol=0.0, abs_tol=1.0 / self.sample_rate_hz
        ):
            raise ValueError("duration_seconds does not match audio_data length")
        if self.timestamp_wall is not None:
            _finite(self.timestamp_wall)
        object.__setattr__(self, "audio_data", np.ascontiguousarray(data))

    def metadata(self) -> dict[str, Any]:
        return {
            "stream_id": self.stream_id,
            "sequence_number": self.sequence_number,
            "timestamp_monotonic": self.timestamp_monotonic,
            "timestamp_wall": self.timestamp_wall,
            "sample_rate_hz": self.sample_rate_hz,
            "channels": self.channels,
            "duration_seconds": self.duration_seconds,
            "sample_count": int(np.asarray(self.audio_data).shape[0]),
        }


@dataclass(frozen=True, slots=True)
class AnalysisWindow:
    stream_id: str
    window_id: str
    start_seconds: float
    end_seconds: float
    audio: np.ndarray
    sequence_start: int | None
    sequence_end: int | None
    contains_gap: bool = False
    is_final: bool = False

    def __post_init__(self) -> None:
        if not self.window_id.strip():
            raise ValueError("window_id must not be empty")
        if self.end_seconds <= self.start_seconds:
            raise ValueError("analysis window end must be after start")
        _finite(self.start_seconds)
        _finite(self.end_seconds)
        data = np.asarray(self.audio)
        if data.ndim != 1 or data.size == 0 or not np.isfinite(data).all():
            raise ValueError("analysis window audio must be finite mono samples")
        object.__setattr__(self, "audio", np.ascontiguousarray(data, dtype=np.float32))

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds

    @property
    def has_sequence_range(self) -> bool:
        return self.sequence_start is not None and self.sequence_end is not None

    def metadata(self) -> dict[str, Any]:
        return {
            "stream_id": self.stream_id,
            "window_id": self.window_id,
            "window_start_seconds": self.start_seconds,
            "window_end_seconds": self.end_seconds,
            "sequence_start": self.sequence_start,
            "sequence_end": self.sequence_end,
            "contains_gap": self.contains_gap,
            "is_final": self.is_final,
        }


@dataclass(frozen=True, slots=True)
class StreamEvent:
    event_type: EventType
    stream_id: str
    created_monotonic: float = field(default_factory=time.monotonic)
    window_id: str | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def as_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "event_type": self.event_type.value,
            "stream_id": self.stream_id,
            "created_monotonic": self.created_monotonic,
            "window_id": self.window_id,
            "payload": dict(self.payload),
        }


@dataclass(frozen=True, slots=True)
class ServiceResult:
    service: str
    status: ServiceStatus
    value: dict[str, Any] | None = None
    error: str | None = None
    latency_ms: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "service": self.service,
            "status": self.status.value,
            "value": self.value,
            "error": self.error,
            "latency_ms": self.latency_ms,
        }


@dataclass(frozen=True, slots=True)
class WindowAnalysisResult:
    window: AnalysisWindow
    synthetic_detection: ServiceResult
    speaker_verification: ServiceResult
    prosody_analysis: ServiceResult
    processing_latency_ms: float
    quality_status: str
    completed_monotonic: float = field(default_factory=time.monotonic)

    def as_dict(self) -> dict[str, Any]:
        return {
            **self.window.metadata(),
            "synthetic_detection": self.synthetic_detection.as_dict(),
            "speaker_verification": self.speaker_verification.as_dict(),
            "prosody_analysis": self.prosody_analysis.as_dict(),
            "processing_latency_ms": self.processing_latency_ms,
            "quality_status": self.quality_status,
            "completed_monotonic": self.completed_monotonic,
        }
