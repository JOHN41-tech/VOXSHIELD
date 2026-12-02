"""Bounded in-memory rolling audio buffer for one streaming source."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from voxshield.streaming.chunk_receiver import IngestedChunk


@dataclass(frozen=True, slots=True)
class BufferStats:
    appended_chunks: int
    buffered_samples: int
    dropped_samples: int
    overflow_count: int


class AudioBuffer:
    """Retain recent chunks without silently hiding overflow or discontinuities."""

    def __init__(self, sample_rate_hz: int, max_duration_seconds: float) -> None:
        if sample_rate_hz <= 0 or max_duration_seconds <= 0:
            raise ValueError("sample_rate_hz and max_duration_seconds must be positive")
        self.sample_rate_hz = sample_rate_hz
        self.max_samples = max(1, round(sample_rate_hz * max_duration_seconds))
        self._chunks: deque[IngestedChunk] = deque()
        self._buffered_samples = 0
        self._appended_chunks = 0
        self._dropped_samples = 0
        self._overflow_count = 0

    @property
    def stats(self) -> BufferStats:
        return BufferStats(
            self._appended_chunks,
            self._buffered_samples,
            self._dropped_samples,
            self._overflow_count,
        )

    @property
    def oldest_timestamp(self) -> float | None:
        return None if not self._chunks else self._chunks[0].chunk.timestamp_monotonic

    @property
    def newest_timestamp(self) -> float | None:
        if not self._chunks:
            return None
        item = self._chunks[-1].chunk
        return item.timestamp_monotonic + item.duration_seconds

    def append(self, item: IngestedChunk) -> None:
        chunk = item.chunk
        if chunk.sample_rate_hz != self.sample_rate_hz or chunk.channels != 1:
            raise ValueError("buffer input format does not match configured mono sample rate")
        samples = int(np.asarray(chunk.audio_data).shape[0])
        self._chunks.append(item)
        self._buffered_samples += samples
        self._appended_chunks += 1
        while self._buffered_samples > self.max_samples and self._chunks:
            removed = self._chunks.popleft()
            removed_samples = int(np.asarray(removed.chunk.audio_data).shape[0])
            self._buffered_samples -= removed_samples
            self._dropped_samples += removed_samples
            self._overflow_count += 1

    def clear(self) -> None:
        self._chunks.clear()
        self._buffered_samples = 0

    def _items_covering(self, start: float, end: float) -> list[IngestedChunk] | None:
        selected = [
            item
            for item in self._chunks
            if item.chunk.timestamp_monotonic < end
            and item.chunk.timestamp_monotonic + item.chunk.duration_seconds > start
        ]
        if not selected:
            return None
        first = selected[0].chunk
        last = selected[-1].chunk
        tolerance = 1.0 / self.sample_rate_hz
        if first.timestamp_monotonic > start + tolerance:
            return None
        if last.timestamp_monotonic + last.duration_seconds < end - tolerance:
            return None
        previous_end = first.timestamp_monotonic
        for item in selected:
            current = item.chunk
            if item.sequence_gap or current.timestamp_monotonic > previous_end + tolerance:
                return None
            previous_end = current.timestamp_monotonic + current.duration_seconds
        return selected

    def extract(self, start: float, end: float) -> tuple[np.ndarray, int | None, int | None] | None:
        """Extract a complete contiguous mono window without mutating the buffer."""
        if end <= start:
            raise ValueError("window end must be after start")
        selected = self._items_covering(start, end)
        if selected is None:
            return None
        pieces: list[np.ndarray] = []
        sequence_start = selected[0].chunk.sequence_number
        sequence_end = selected[-1].chunk.sequence_number
        for item in selected:
            chunk = item.chunk
            data = np.asarray(chunk.audio_data, dtype=np.float32)
            chunk_start = chunk.timestamp_monotonic
            left = max(0, round((start - chunk_start) * self.sample_rate_hz))
            right = min(data.shape[0], round((end - chunk_start) * self.sample_rate_hz))
            if right > left:
                pieces.append(data[left:right])
        if not pieces:
            return None
        audio = np.concatenate(pieces)
        expected = round((end - start) * self.sample_rate_hz)
        if audio.size != expected:
            return None
        return audio, sequence_start, sequence_end
