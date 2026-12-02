"""Sliding analysis-window generation over a bounded audio buffer."""

from __future__ import annotations

import uuid

from voxshield.streaming.audio_buffer import AudioBuffer
from voxshield.streaming.contracts import AnalysisWindow


class WindowManager:
    """Generate each eligible overlapping window once, in stream-timeline order."""

    def __init__(self, buffer: AudioBuffer, window_seconds: float, hop_seconds: float) -> None:
        if window_seconds <= 0 or hop_seconds <= 0:
            raise ValueError("window_seconds and hop_seconds must be positive")
        if hop_seconds > window_seconds:
            raise ValueError("hop_seconds cannot exceed window_seconds")
        self.buffer = buffer
        self.window_seconds = window_seconds
        self.hop_seconds = hop_seconds
        self._next_start: float | None = None
        self._stream_id: str | None = None
        self._generated = 0

    @property
    def generated_count(self) -> int:
        return self._generated

    def reset(self) -> None:
        self._next_start = None
        self._stream_id = None
        self._generated = 0

    def poll(self, stream_id: str) -> list[AnalysisWindow]:
        """Return newly available complete windows; incomplete/gapped windows are skipped."""
        if not stream_id.strip():
            raise ValueError("stream_id must not be empty")
        if self._stream_id is not None and self._stream_id != stream_id:
            raise ValueError("window manager cannot be shared by multiple streams")
        self._stream_id = stream_id
        oldest = self.buffer.oldest_timestamp
        newest = self.buffer.newest_timestamp
        if oldest is None or newest is None:
            return []
        if self._next_start is None:
            self._next_start = oldest
        elif self._next_start < oldest:
            steps = int((oldest - self._next_start) // self.hop_seconds) + 1
            self._next_start += steps * self.hop_seconds

        windows: list[AnalysisWindow] = []
        while self._next_start + self.window_seconds <= newest + 1e-9:
            start = self._next_start
            end = start + self.window_seconds
            extracted = self.buffer.extract(start, end)
            self._next_start += self.hop_seconds
            if extracted is None:
                continue
            audio, sequence_start, sequence_end = extracted
            windows.append(
                AnalysisWindow(
                    stream_id=stream_id,
                    window_id=str(uuid.uuid4()),
                    start_seconds=start,
                    end_seconds=end,
                    audio=audio,
                    sequence_start=sequence_start,
                    sequence_end=sequence_end,
                )
            )
            self._generated += 1
        return windows
