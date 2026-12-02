"""Streaming adapter for the existing deterministic Phase 1 VAD."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from voxshield.audio.vad import SpeechMask
from voxshield.streaming.contracts import EventType, StreamEvent


class StreamingVad(Protocol):
    def detect(self, samples: np.ndarray, sample_rate: int) -> SpeechMask: ...


@dataclass(frozen=True, slots=True)
class VadObservation:
    speech_active: bool
    speech_seconds: float
    usable: bool
    mask: SpeechMask | None
    gap: bool = False


class VadController:
    """Run a swappable VAD per chunk and emit only actual state transitions."""

    def __init__(self, stream_id: str, detector: StreamingVad, sample_rate_hz: int) -> None:
        if not stream_id.strip() or sample_rate_hz <= 0:
            raise ValueError("stream_id and sample_rate_hz must be valid")
        self.stream_id = stream_id
        self.detector = detector
        self.sample_rate_hz = sample_rate_hz
        self._active = False
        self._active_seconds = 0.0

    @property
    def speech_active(self) -> bool:
        return self._active

    @property
    def speech_seconds(self) -> float:
        return self._active_seconds

    def process(
        self,
        audio: np.ndarray,
        *,
        timestamp_seconds: float,
        gap: bool = False,
    ) -> tuple[VadObservation, list[StreamEvent]]:
        if gap:
            events = []
            if self._active:
                events.append(
                    StreamEvent(
                        EventType.SPEECH_ENDED,
                        self.stream_id,
                        payload={"reason": "audio_gap", "speech_seconds": self._active_seconds},
                    )
                )
            self._active = False
            self._active_seconds = 0.0
            return VadObservation(False, 0.0, False, None, True), events

        mask = self.detector.detect(np.asarray(audio, dtype=np.float32), self.sample_rate_hz)
        active = mask.has_speech
        events: list[StreamEvent] = []
        if active and not self._active:
            events.append(
                StreamEvent(
                    EventType.SPEECH_STARTED,
                    self.stream_id,
                    payload={"timestamp_seconds": timestamp_seconds},
                )
            )
            self._active_seconds = 0.0
        elif not active and self._active:
            events.append(
                StreamEvent(
                    EventType.SPEECH_ENDED,
                    self.stream_id,
                    payload={
                        "timestamp_seconds": timestamp_seconds,
                        "speech_seconds": self._active_seconds,
                    },
                )
            )
            self._active_seconds = 0.0
        if active:
            self._active_seconds += mask.speech_seconds
        self._active = active
        return VadObservation(active, mask.speech_seconds, mask.has_speech, mask), events

    def reset(self) -> None:
        self._active = False
        self._active_seconds = 0.0
