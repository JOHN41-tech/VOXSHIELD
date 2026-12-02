import json

import numpy as np
import pytest

from voxshield.streaming.config import BackpressurePolicy, StreamingConfig
from voxshield.streaming.contracts import (
    AnalysisWindow,
    AudioChunk,
    EventType,
    ServiceResult,
    ServiceStatus,
    StreamEvent,
    StreamState,
    WindowAnalysisResult,
)


def _samples(count: int = 3_200) -> np.ndarray:
    return np.zeros(count, dtype=np.float32)


def test_streaming_defaults_are_bounded_and_derived() -> None:
    config = StreamingConfig()
    assert config.chunk_samples == 3_200
    assert config.analysis_window_samples == 48_000
    assert config.hop_samples == 12_000
    assert config.backpressure_policy is BackpressurePolicy.DROP_OLDEST


def test_streaming_config_rejects_unbounded_geometry() -> None:
    with pytest.raises(ValueError, match="max_buffer_seconds"):
        StreamingConfig(max_buffer_seconds=2.0)


def test_chunk_validates_metadata_and_hides_no_audio_in_metadata() -> None:
    chunk = AudioChunk("stream-1", 0, 10.0, 16_000, 1, _samples(), 0.2)
    metadata = chunk.metadata()
    assert metadata["sample_count"] == 3_200
    assert "audio_data" not in metadata
    with pytest.raises(ValueError, match="duration_seconds"):
        AudioChunk("stream-1", 0, 10.0, 16_000, 1, _samples(), 1.0)


def test_window_and_event_serialization_are_machine_readable_without_audio() -> None:
    window = AnalysisWindow("stream-1", "window-1", 0.0, 0.2, _samples(), 0, 0)
    result = WindowAnalysisResult(
        window,
        ServiceResult("phase4", ServiceStatus.UNAVAILABLE),
        ServiceResult("phase5", ServiceStatus.INCONCLUSIVE),
        ServiceResult("phase6", ServiceStatus.COMPLETED, {"status": "COMPLETED"}),
        2.5,
        "PASS",
    )
    event = StreamEvent(EventType.ANALYSIS_COMPLETED, "stream-1", window_id="window-1", payload=result.as_dict())
    body = json.dumps(event.as_dict(), allow_nan=False)
    assert "audio_data" not in body
    assert StreamState.ACTIVE.value == "ACTIVE"
