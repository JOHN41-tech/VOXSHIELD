import asyncio

import numpy as np
import pytest

from voxshield.streaming.config import StreamingConfig
from voxshield.streaming.contracts import AudioChunk, EventType, StreamState
from voxshield.streaming.event_manager import EventManager
from voxshield.streaming.exceptions import ChunkValidationError
from voxshield.streaming.stream_manager import StreamManager


def _config() -> StreamingConfig:
    return StreamingConfig(
        chunk_duration_seconds=0.5,
        analysis_window_seconds=1.0,
        hop_seconds=0.5,
        max_buffer_seconds=2.0,
        max_queue_size=2,
    )


def _chunk(stream_id: str, sequence: int) -> AudioChunk:
    return AudioChunk(
        stream_id, sequence, sequence * 0.5, 16_000, 1,
        np.ones(8_000, dtype=np.float32), 0.5,
    )


def test_sessions_are_isolated_and_stop_clears_state() -> None:
    async def run() -> None:
        manager = StreamManager(_config())
        first = manager.create("one")
        second = manager.create("two")
        await first.start()
        await second.start()
        assert first.state is StreamState.ACTIVE
        await first.ingest(_chunk("one", 0))
        assert first.buffer.stats.appended_chunks == 1
        assert second.buffer.stats.appended_chunks == 0
        await first.stop()
        assert first.state is StreamState.STOPPED
        assert first.buffer.stats.buffered_samples == 0
        await second.stop()

    asyncio.run(run())


def test_invalid_lifecycle_and_stream_mismatch_are_rejected() -> None:
    async def run() -> None:
        session = StreamManager(_config()).create("one")
        with pytest.raises(RuntimeError):
            await session.ingest(_chunk("one", 0))
        await session.start()
        with pytest.raises(ChunkValidationError):
            await session.ingest(_chunk("two", 0))
        await session.stop()

    asyncio.run(run())


def test_event_manager_retains_bounded_metadata_only_events() -> None:
    manager = EventManager(max_events=2, max_results=1)
    for index in range(3):
        manager.publish(
            type("Event", (), {
                "event_type": EventType.AUDIO_CHUNK_RECEIVED,
                "stream_id": "s",
                "created_monotonic": float(index),
                "window_id": None,
                "payload": {"sequence": index},
                "event_id": str(index),
            })()
        )
    assert len(manager.events()) == 2
    assert manager.events()[0].payload == {"sequence": 1}
