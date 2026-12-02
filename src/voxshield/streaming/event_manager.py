"""Bounded event delivery and rolling result retention."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable

from voxshield.streaming.contracts import StreamEvent, WindowAnalysisResult


class EventManager:
    """Keep event payloads metadata-only and bounded in memory."""

    def __init__(self, max_events: int = 256, max_results: int = 32) -> None:
        if max_events <= 0 or max_results <= 0:
            raise ValueError("event and result retention limits must be positive")
        self._events: deque[StreamEvent] = deque(maxlen=max_events)
        self._results: deque[WindowAnalysisResult] = deque(maxlen=max_results)
        self._queue: asyncio.Queue[StreamEvent] = asyncio.Queue(maxsize=max_events)
        self._callbacks: list[Callable[[StreamEvent], None]] = []

    def subscribe(self, callback: Callable[[StreamEvent], None]) -> None:
        self._callbacks.append(callback)

    def publish(self, event: StreamEvent) -> None:
        safe = StreamEvent(
            event.event_type,
            event.stream_id,
            created_monotonic=event.created_monotonic,
            window_id=event.window_id,
            payload=dict(event.payload),
            event_id=event.event_id,
        )
        self._events.append(safe)
        if self._queue.full():
            self._queue.get_nowait()
        self._queue.put_nowait(safe)
        for callback in tuple(self._callbacks):
            callback(safe)

    def record_result(self, result: WindowAnalysisResult) -> None:
        self._results.append(result)

    async def next_event(self) -> StreamEvent:
        return await self._queue.get()

    def events(self) -> tuple[StreamEvent, ...]:
        return tuple(self._events)

    def results(self) -> tuple[WindowAnalysisResult, ...]:
        return tuple(self._results)

    def clear(self) -> None:
        self._events.clear()
        self._results.clear()
        while not self._queue.empty():
            self._queue.get_nowait()
