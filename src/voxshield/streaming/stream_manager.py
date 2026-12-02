"""Lifecycle orchestration for isolated streaming sessions."""

from __future__ import annotations

from dataclasses import dataclass

from voxshield.audio.vad import EnergyVadDetector
from voxshield.streaming.audio_buffer import AudioBuffer
from voxshield.streaming.chunk_receiver import ChunkReceiver
from voxshield.streaming.config import StreamingConfig
from voxshield.streaming.contracts import AudioChunk, EventType, StreamEvent, StreamState
from voxshield.streaming.event_manager import EventManager
from voxshield.streaming.inference_scheduler import InferenceScheduler
from voxshield.streaming.service_adapters import AdapterBundle
from voxshield.streaming.vad_controller import VadController
from voxshield.streaming.window_manager import WindowManager


@dataclass(slots=True)
class StreamSession:
    stream_id: str
    config: StreamingConfig
    receiver: ChunkReceiver
    buffer: AudioBuffer
    windows: WindowManager
    vad: VadController
    scheduler: InferenceScheduler
    events: EventManager
    state: StreamState = StreamState.CREATED

    async def start(self) -> None:
        if self.state is not StreamState.CREATED:
            raise RuntimeError(f"cannot start stream from {self.state}")
        self.state = StreamState.INITIALIZING
        await self.scheduler.start()
        self.state = StreamState.ACTIVE
        self.events.publish(StreamEvent(EventType.STREAM_STARTED, self.stream_id))

    async def ingest(self, chunk: AudioChunk) -> int:
        if self.state is not StreamState.ACTIVE:
            raise RuntimeError(f"cannot ingest while stream is {self.state}")
        accepted = self.receiver.accept(chunk)
        if accepted.sequence_gap:
            self.events.publish(
                StreamEvent(
                    EventType.AUDIO_GAP_DETECTED,
                    self.stream_id,
                    payload={
                        "missing_chunks": accepted.sequence_gap,
                        "sequence_number": chunk.sequence_number,
                    },
                )
            )
        self.buffer.append(accepted)
        _, vad_events = self.vad.process(
            chunk.audio_data,
            timestamp_seconds=chunk.timestamp_monotonic,
            gap=accepted.contains_discontinuity,
        )
        for event in vad_events:
            self.events.publish(event)
        count = 0
        for window in self.windows.poll(self.stream_id):
            self.events.publish(
                StreamEvent(
                    EventType.ANALYSIS_WINDOW_CREATED,
                    self.stream_id,
                    window_id=window.window_id,
                    payload=window.metadata(),
                )
            )
            if await self.scheduler.submit(window):
                count += 1
            else:
                self.events.publish(
                    StreamEvent(
                        EventType.WINDOW_DROPPED,
                        self.stream_id,
                        window_id=window.window_id,
                        payload={"reason": "backpressure"},
                    )
                )
        return count

    async def stop(self) -> None:
        if self.state in (StreamState.STOPPED, StreamState.FAILED):
            return
        self.state = StreamState.STOPPING
        await self.scheduler.stop()
        await self.drain_results()
        self.buffer.clear()
        self.windows.reset()
        self.vad.reset()
        self.state = StreamState.STOPPED
        self.events.publish(StreamEvent(EventType.STREAM_STOPPED, self.stream_id))

    async def drain_results(self) -> int:
        """Move all currently available scheduler results into rolling retention."""
        drained = 0
        for result in self.scheduler.drain_results():
            self.events.record_result(result)
            self.events.publish(
                StreamEvent(
                    EventType.ANALYSIS_COMPLETED,
                    self.stream_id,
                    window_id=result.window.window_id,
                    payload={
                        "quality_status": result.quality_status,
                        "processing_latency_ms": result.processing_latency_ms,
                    },
                )
            )
            drained += 1
        return drained


class StreamManager:
    """Own multiple independent sessions keyed by stream ID."""

    def __init__(self, config: StreamingConfig | None = None) -> None:
        self.config = config or StreamingConfig()
        self.sessions: dict[str, StreamSession] = {}

    def create(self, stream_id: str, bundle: AdapterBundle | None = None) -> StreamSession:
        if stream_id in self.sessions:
            raise ValueError(f"stream already exists: {stream_id}")
        session_events = EventManager(self.config.event_queue_size, self.config.result_retention)
        buffer = AudioBuffer(self.config.sample_rate_hz, self.config.max_buffer_seconds)
        session = StreamSession(
            stream_id=stream_id,
            config=self.config,
            receiver=ChunkReceiver(stream_id, self.config.sample_rate_hz, self.config.channels),
            buffer=buffer,
            windows=WindowManager(
                buffer,
                self.config.analysis_window_seconds,
                self.config.hop_seconds,
            ),
            vad=VadController(stream_id, EnergyVadDetector(), self.config.sample_rate_hz),
            scheduler=InferenceScheduler(self.config, bundle or AdapterBundle()),
            events=session_events,
        )
        self.sessions[stream_id] = session
        return session

    async def remove(self, stream_id: str) -> None:
        session = self.sessions.pop(stream_id, None)
        if session is not None:
            await session.stop()
