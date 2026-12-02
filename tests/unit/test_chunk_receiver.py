import numpy as np
import pytest

from voxshield.streaming.chunk_receiver import ChunkReceiver
from voxshield.streaming.contracts import AudioChunk
from voxshield.streaming.exceptions import (
    ChunkValidationError,
    DuplicateChunkError,
    StreamDiscontinuityError,
)


def _chunk(sequence: int, *, timestamp: float | None = None, stream_id: str = "s") -> AudioChunk:
    return AudioChunk(
        stream_id,
        sequence,
        sequence * 0.2 if timestamp is None else timestamp,
        16_000,
        1,
        np.zeros(3_200, dtype=np.float32),
        0.2,
    )


def test_ordered_chunks_are_accepted() -> None:
    receiver = ChunkReceiver("s", 16_000)
    assert receiver.accept(_chunk(0)).contains_discontinuity is False
    assert receiver.accept(_chunk(1)).contains_discontinuity is False
    assert receiver.stats.accepted_count == 2


def test_duplicate_and_out_of_order_chunks_are_rejected_and_counted() -> None:
    receiver = ChunkReceiver("s", 16_000)
    receiver.accept(_chunk(0))
    with pytest.raises(DuplicateChunkError):
        receiver.accept(_chunk(0))
    receiver.accept(_chunk(1))
    with pytest.raises(StreamDiscontinuityError):
        receiver.accept(_chunk(0))
    assert receiver.stats.duplicate_count == 1
    assert receiver.stats.out_of_order_count == 1


def test_missing_sequence_is_accepted_with_explicit_gap() -> None:
    receiver = ChunkReceiver("s", 16_000)
    receiver.accept(_chunk(0))
    accepted = receiver.accept(_chunk(3, timestamp=0.8))
    assert accepted.sequence_gap == 2
    assert accepted.contains_discontinuity is True
    assert receiver.stats.missing_chunk_count == 2


def test_source_metadata_change_and_stream_id_are_rejected() -> None:
    receiver = ChunkReceiver("s", 16_000)
    receiver.accept(_chunk(0))
    with pytest.raises(ChunkValidationError, match="stream_id"):
        receiver.accept(_chunk(1, stream_id="other"))
    changed_rate = AudioChunk("s", 1, 0.2, 8_000, 1, np.zeros(1_600), 0.2)
    with pytest.raises(ChunkValidationError, match="sample-rate"):
        receiver.accept(changed_rate)


def test_reset_allows_a_new_source_sequence() -> None:
    receiver = ChunkReceiver("s", 16_000)
    receiver.accept(_chunk(4))
    receiver.reset()
    assert receiver.accept(_chunk(0)).sequence_gap == 0
