"""Chunk sequencing and discontinuity detection for streaming inputs."""

from __future__ import annotations

from dataclasses import dataclass

from voxshield.streaming.contracts import AudioChunk
from voxshield.streaming.exceptions import (
    ChunkValidationError,
    DuplicateChunkError,
    StreamDiscontinuityError,
)


@dataclass(frozen=True, slots=True)
class IngestedChunk:
    """Accepted chunk plus timeline diagnostics for downstream buffering."""

    chunk: AudioChunk
    sequence_gap: int = 0
    timestamp_gap_seconds: float = 0.0

    @property
    def contains_discontinuity(self) -> bool:
        return self.sequence_gap > 0 or self.timestamp_gap_seconds > 0.0


@dataclass(frozen=True, slots=True)
class ReceiverStats:
    received_count: int
    accepted_count: int
    duplicate_count: int
    out_of_order_count: int
    gap_count: int
    missing_chunk_count: int


class ChunkReceiver:
    """Validate one stream's chunk order without fabricating missing audio."""

    def __init__(self, stream_id: str, sample_rate_hz: int, channels: int = 1) -> None:
        if not stream_id.strip():
            raise ValueError("stream_id must not be empty")
        if sample_rate_hz <= 0 or channels <= 0:
            raise ValueError("sample_rate_hz and channels must be positive")
        self.stream_id = stream_id
        self.sample_rate_hz = sample_rate_hz
        self.channels = channels
        self._last_sequence: int | None = None
        self._last_timestamp: float | None = None
        self._received_count = 0
        self._accepted_count = 0
        self._duplicate_count = 0
        self._out_of_order_count = 0
        self._gap_count = 0
        self._missing_chunk_count = 0

    @property
    def expected_sequence(self) -> int:
        return 0 if self._last_sequence is None else self._last_sequence + 1

    @property
    def stats(self) -> ReceiverStats:
        return ReceiverStats(
            received_count=self._received_count,
            accepted_count=self._accepted_count,
            duplicate_count=self._duplicate_count,
            out_of_order_count=self._out_of_order_count,
            gap_count=self._gap_count,
            missing_chunk_count=self._missing_chunk_count,
        )

    def accept(self, chunk: AudioChunk) -> IngestedChunk:
        """Validate and accept a chunk, preserving sequence gaps explicitly."""
        self._received_count += 1
        if chunk.stream_id != self.stream_id:
            raise ChunkValidationError("chunk stream_id does not match receiver")
        if chunk.sample_rate_hz != self.sample_rate_hz:
            raise ChunkValidationError("sample-rate changes require a stream reset")
        if chunk.channels != self.channels:
            raise ChunkValidationError("channel-count changes require a stream reset")
        if self._last_sequence is not None and chunk.sequence_number <= self._last_sequence:
            if chunk.sequence_number == self._last_sequence:
                self._duplicate_count += 1
                raise DuplicateChunkError("duplicate chunk sequence number")
            self._out_of_order_count += 1
            raise StreamDiscontinuityError("out-of-order chunk sequence number")
        if self._last_timestamp is not None and chunk.timestamp_monotonic < self._last_timestamp:
            self._out_of_order_count += 1
            raise StreamDiscontinuityError("chunk monotonic timestamp moved backwards")

        sequence_gap = (
            0
            if self._last_sequence is None
            else chunk.sequence_number - self.expected_sequence
        )
        expected_timestamp = (
            chunk.timestamp_monotonic
            if self._last_timestamp is None
            else self._last_timestamp + chunk.duration_seconds
        )
        timestamp_gap = max(0.0, chunk.timestamp_monotonic - expected_timestamp)
        if sequence_gap > 0:
            self._gap_count += 1
            self._missing_chunk_count += sequence_gap
        self._last_sequence = chunk.sequence_number
        self._last_timestamp = chunk.timestamp_monotonic
        self._accepted_count += 1
        return IngestedChunk(chunk, sequence_gap, timestamp_gap)

    def reset(self) -> None:
        """Reset sequence expectations after an explicit source restart."""
        self._last_sequence = None
        self._last_timestamp = None
