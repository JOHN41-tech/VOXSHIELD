"""Replaceable replay and microphone audio sources for streaming sessions."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import soundfile as sf

from voxshield.streaming.config import StreamingConfig
from voxshield.streaming.contracts import AudioChunk


def replay_audio(
    path: str | Path,
    stream_id: str,
    config: StreamingConfig,
    *,
    realtime: bool | None = None,
) -> Iterator[AudioChunk]:
    """Yield canonical mono chunks from a file, optionally paced in real time."""
    samples, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    data = np.asarray(samples, dtype=np.float32)
    if data.ndim == 2:
        data = data.mean(axis=1, dtype=np.float32)
    if sample_rate != config.sample_rate_hz:
        raise ValueError(
            f"replay sample rate {sample_rate} does not match configured {config.sample_rate_hz}"
        )
    chunk_samples = config.chunk_samples
    use_realtime = config.replay_realtime if realtime is None else realtime
    started = time.monotonic()
    for sequence, start in enumerate(range(0, data.size, chunk_samples)):
        chunk = np.ascontiguousarray(data[start : start + chunk_samples])
        duration = chunk.size / float(sample_rate)
        timestamp = start / float(sample_rate)
        if use_realtime:
            target = started + timestamp
            delay = target - time.monotonic()
            if delay > 0:
                time.sleep(delay)
        yield AudioChunk(
            stream_id,
            sequence,
            timestamp,
            sample_rate,
            1,
            chunk,
            duration,
            timestamp_wall=time.time(),
        )


def list_microphone_devices() -> list[dict[str, object]]:
    """List capture devices when optional ``sounddevice`` support is installed."""
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError("microphone support requires the optional sounddevice package") from exc
    return [dict(device) for device in sd.query_devices() if device["max_input_channels"] > 0]


class MicrophoneSource:
    """Callback-backed microphone source; raw audio remains in a bounded queue."""

    def __init__(self, stream_id: str, config: StreamingConfig) -> None:
        self.stream_id = stream_id
        self.config = config
        self._stream = None
        self._queue: list[np.ndarray] = []
        self._sequence = 0
        self._timestamp = 0.0

    def start(self) -> None:
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise RuntimeError(
                "microphone support requires the optional sounddevice package"
            ) from exc
        if self._stream is not None:
            raise RuntimeError("microphone source is already started")

        def callback(indata, frames, timing, status):
            del frames, timing
            if status:
                return
            self._queue.append(np.asarray(indata[:, 0], dtype=np.float32).copy())

        self._stream = sd.InputStream(
            samplerate=self.config.sample_rate_hz,
            channels=self.config.channels,
            blocksize=self.config.chunk_samples,
            device=self.config.input_device,
            callback=callback,
        )
        self._stream.start()

    def read(self) -> AudioChunk | None:
        if not self._queue:
            return None
        audio = self._queue.pop(0)
        duration = audio.size / float(self.config.sample_rate_hz)
        chunk = AudioChunk(
            self.stream_id,
            self._sequence,
            self._timestamp,
            self.config.sample_rate_hz,
            1,
            audio,
            duration,
            timestamp_wall=time.time(),
        )
        self._sequence += 1
        self._timestamp += duration
        return chunk

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self._queue.clear()
