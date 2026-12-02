"""Low-overhead metrics for streaming throughput, latency, gaps, and drops."""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field


@dataclass(slots=True)
class StreamingMetrics:
    chunks_received: int = 0
    windows_created: int = 0
    windows_completed: int = 0
    windows_dropped: int = 0
    gaps_detected: int = 0
    _latencies_ms: list[float] = field(default_factory=list)

    def record_chunk(self) -> None:
        self.chunks_received += 1

    def record_window_created(self) -> None:
        self.windows_created += 1

    def record_window_completed(self, latency_ms: float) -> None:
        self.windows_completed += 1
        self._latencies_ms.append(float(latency_ms))

    def record_drop(self) -> None:
        self.windows_dropped += 1

    def record_gap(self) -> None:
        self.gaps_detected += 1

    def snapshot(self, elapsed_seconds: float) -> dict[str, float | int | None]:
        if elapsed_seconds <= 0:
            raise ValueError("elapsed_seconds must be positive")
        return {
            "chunks_received": self.chunks_received,
            "windows_created": self.windows_created,
            "windows_completed": self.windows_completed,
            "windows_dropped": self.windows_dropped,
            "gaps_detected": self.gaps_detected,
            "throughput_windows_per_second": self.windows_completed / elapsed_seconds,
            "latency_p50_ms": (
                statistics.median(self._latencies_ms) if self._latencies_ms else None
            ),
            "latency_max_ms": max(self._latencies_ms) if self._latencies_ms else None,
        }

    def reset(self) -> None:
        self.chunks_received = 0
        self.windows_created = 0
        self.windows_completed = 0
        self.windows_dropped = 0
        self.gaps_detected = 0
        self._latencies_ms.clear()
