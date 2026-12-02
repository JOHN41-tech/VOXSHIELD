"""Validated configuration for streaming orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any


class BackpressurePolicy(StrEnum):
    DROP_OLDEST = "drop_oldest"
    DROP_NEWEST = "drop_newest"


@dataclass(frozen=True, slots=True)
class StreamingConfig:
    """Engineering defaults for near-real-time replay and live capture."""

    sample_rate_hz: int = 16_000
    channels: int = 1
    chunk_duration_seconds: float = 0.2
    analysis_window_seconds: float = 3.0
    hop_seconds: float = 0.75
    max_buffer_seconds: float = 12.0
    max_queue_size: int = 4
    worker_count: int = 1
    per_service_concurrency: int = 1
    inference_timeout_seconds: float = 5.0
    result_retention: int = 32
    backpressure_policy: BackpressurePolicy = BackpressurePolicy.DROP_OLDEST
    min_speech_seconds: float = 0.25
    emit_chunk_events: bool = False
    event_queue_size: int = 256
    input_device: str | int | None = None
    replay_realtime: bool = True

    def __post_init__(self) -> None:
        positive = {
            "sample_rate_hz": self.sample_rate_hz,
            "channels": self.channels,
            "chunk_duration_seconds": self.chunk_duration_seconds,
            "analysis_window_seconds": self.analysis_window_seconds,
            "hop_seconds": self.hop_seconds,
            "max_buffer_seconds": self.max_buffer_seconds,
            "max_queue_size": self.max_queue_size,
            "worker_count": self.worker_count,
            "per_service_concurrency": self.per_service_concurrency,
            "inference_timeout_seconds": self.inference_timeout_seconds,
            "result_retention": self.result_retention,
            "event_queue_size": self.event_queue_size,
        }
        if any(float(value) <= 0.0 for value in positive.values()):
            raise ValueError("streaming configuration values must be positive")
        if self.channels != 1:
            raise ValueError("Phase 7 internal streaming contract requires mono channels=1")
        if self.hop_seconds > self.analysis_window_seconds:
            raise ValueError("hop_seconds cannot exceed analysis_window_seconds")
        if self.max_buffer_seconds < self.analysis_window_seconds:
            raise ValueError("max_buffer_seconds must hold one complete analysis window")
        if self.chunk_duration_seconds > self.max_buffer_seconds:
            raise ValueError("chunk_duration_seconds cannot exceed max_buffer_seconds")
        if self.min_speech_seconds > self.analysis_window_seconds:
            raise ValueError("min_speech_seconds cannot exceed analysis_window_seconds")
        object.__setattr__(
            self, "backpressure_policy", BackpressurePolicy(self.backpressure_policy)
        )

    @property
    def chunk_samples(self) -> int:
        return round(self.sample_rate_hz * self.chunk_duration_seconds)

    @property
    def analysis_window_samples(self) -> int:
        return round(self.sample_rate_hz * self.analysis_window_seconds)

    @property
    def hop_samples(self) -> int:
        return round(self.sample_rate_hz * self.hop_seconds)

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> StreamingConfig:
        allowed = set(cls.__dataclass_fields__)
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"unknown streaming configuration keys: {sorted(unknown)}")
        return cls(**values)


def load_streaming_config(path: str | Path | None = None) -> StreamingConfig:
    """Load YAML configuration when PyYAML is installed, otherwise use defaults."""
    if path is None:
        return StreamingConfig()
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(target)
    try:
        import yaml
    except ImportError:
        return StreamingConfig()
    values = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    if not isinstance(values, dict):
        raise ValueError("streaming configuration root must be a mapping")
    return StreamingConfig.from_mapping(values)
