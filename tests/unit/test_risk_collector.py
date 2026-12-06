import numpy as np

from voxshield.risk.evidence_collector import EvidenceCollector
from voxshield.risk.schemas import EvidenceSource, EvidenceStatus
from voxshield.streaming.contracts import (
    AnalysisWindow,
    EventType,
    ServiceResult,
    ServiceStatus,
    StreamEvent,
    WindowAnalysisResult,
)


def _result(stream_id: str = "s", window_id: str = "w") -> WindowAnalysisResult:
    window = AnalysisWindow(stream_id, window_id, 1.0, 2.0, np.zeros(16_000), 1, 2)
    return WindowAnalysisResult(
        window,
        ServiceResult(
            "synthetic_detection",
            ServiceStatus.COMPLETED,
            value={"synthetic_probability": 0.8, "model_version": "det-v1"},
        ),
        ServiceResult(
            "speaker_verification",
            ServiceStatus.INCONCLUSIVE,
            error="PROFILE_ID_REQUIRED",
        ),
        ServiceResult(
            "prosody_analysis",
            ServiceStatus.UNAVAILABLE,
            error="BASELINE_NOT_FOUND",
        ),
        4.0,
        "INCONCLUSIVE",
    )


def test_collector_preserves_three_independent_service_records() -> None:
    collector = EvidenceCollector()
    records = collector.collect_window_result(_result())
    assert len(records) == 3
    assert {record.source for record in records} == {
        EvidenceSource.PHASE4_SYNTHETIC,
        EvidenceSource.PHASE5_SPEAKER,
        EvidenceSource.PHASE6_PROSODY,
    }
    assert records[0].status is EvidenceStatus.COMPLETED
    assert collector.for_window("s", "w") == records


def test_duplicate_window_result_is_ignored_but_other_stream_is_kept() -> None:
    collector = EvidenceCollector()
    assert len(collector.collect_window_result(_result())) == 3
    assert collector.collect_window_result(_result()) == ()
    assert len(collector.collect_window_result(_result("other", "w"))) == 3
    assert len(collector.for_stream("s")) == 3


def test_phase7_event_is_deduplicated() -> None:
    collector = EvidenceCollector()
    event = StreamEvent(EventType.AUDIO_GAP_DETECTED, "s", event_id="event-1", payload={"missing": 2})
    record = collector.collect_event(event)
    assert record is not None
    assert record.source is EvidenceSource.PHASE7_STREAMING
    assert record.status is EvidenceStatus.OBSERVED
    assert collector.collect_event(event) is None
