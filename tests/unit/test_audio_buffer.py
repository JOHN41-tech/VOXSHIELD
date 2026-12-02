import numpy as np

from voxshield.streaming.audio_buffer import AudioBuffer
from voxshield.streaming.chunk_receiver import ChunkReceiver
from voxshield.streaming.contracts import AudioChunk
from voxshield.streaming.window_manager import WindowManager


def _accepted(receiver: ChunkReceiver, sequence: int, timestamp: float, seconds: float = 1.0):
    samples = round(16_000 * seconds)
    chunk = AudioChunk(
        "s", sequence, timestamp, 16_000, 1,
        np.full(samples, sequence, dtype=np.float32), seconds,
    )
    return receiver.accept(chunk)


def test_buffer_extracts_contiguous_audio_and_tracks_sequence_range() -> None:
    receiver = ChunkReceiver("s", 16_000)
    buffer = AudioBuffer(16_000, 4.0)
    buffer.append(_accepted(receiver, 0, 0.0))
    buffer.append(_accepted(receiver, 1, 1.0))
    extracted = buffer.extract(0.5, 1.5)
    assert extracted is not None
    audio, first, last = extracted
    assert audio.shape == (16_000,)
    assert first == 0 and last == 1
    assert audio[0] == 0 and audio[-1] == 1


def test_overflow_drops_oldest_chunks_and_is_accounted_for() -> None:
    receiver = ChunkReceiver("s", 16_000)
    buffer = AudioBuffer(16_000, 1.5)
    for sequence in range(3):
        buffer.append(_accepted(receiver, sequence, float(sequence)))
    assert buffer.stats.overflow_count == 2
    assert buffer.stats.dropped_samples == 32_000
    assert buffer.oldest_timestamp == 2.0


def test_window_manager_generates_overlapping_windows_once() -> None:
    receiver = ChunkReceiver("s", 16_000)
    buffer = AudioBuffer(16_000, 5.0)
    for sequence in range(4):
        buffer.append(_accepted(receiver, sequence, float(sequence)))
    manager = WindowManager(buffer, 2.0, 1.0)
    windows = manager.poll("s")
    assert [(w.start_seconds, w.end_seconds) for w in windows] == [(0.0, 2.0), (1.0, 3.0), (2.0, 4.0)]
    assert manager.poll("s") == []


def test_gap_is_not_used_to_fabricate_a_window() -> None:
    receiver = ChunkReceiver("s", 16_000)
    buffer = AudioBuffer(16_000, 5.0)
    buffer.append(_accepted(receiver, 0, 0.0))
    buffer.append(_accepted(receiver, 2, 2.0))
    manager = WindowManager(buffer, 2.0, 1.0)
    assert manager.poll("s") == []
