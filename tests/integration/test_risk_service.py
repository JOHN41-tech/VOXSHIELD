import numpy as np

from voxshield.risk.risk_service import RiskService
from voxshield.risk.schemas import AssessmentStatus, ContextInput
from voxshield.streaming.contracts import (
    AnalysisWindow,
    ServiceResult,
    ServiceStatus,
    WindowAnalysisResult,
)


def _result(stream_id: str = "s", window_id: str = "w") -> WindowAnalysisResult:
    window = AnalysisWindow(stream_id, window_id, 0.0, 1.0, np.zeros(16_000), 0, 0)
    return WindowAnalysisResult(
        window,
        ServiceResult(
            "synthetic_detection",
            ServiceStatus.COMPLETED,
            value={"synthetic_probability": 0.9, "model_version": "det-v1"},
        ),
        ServiceResult("speaker_verification", ServiceStatus.INCONCLUSIVE, error="PROFILE_ID_REQUIRED"),
        ServiceResult("prosody_analysis", ServiceStatus.UNAVAILABLE, error="NOT_CONFIGURED"),
        3.0,
        "INCONCLUSIVE",
    )


def test_risk_service_ingests_real_stream_result_and_preserves_provisional_status() -> None:
    service = RiskService()
    service.add_context(ContextInput("s", financial_action_requested=True, context_source="operator"))
    assessment = service.ingest_window_result(_result(), reference_timestamp=1.0)
    assert assessment.stream_id == "s"
    assert assessment.risk_score is not None
    assert assessment.assessment_status is AssessmentStatus.PROVISIONAL
    assert assessment.calibration_status == "UNCALIBRATED"
    assert assessment.evidence["features"]["synthetic_score"] == 0.9
    assert assessment.recommendation_hints


def test_risk_service_does_not_mix_streams() -> None:
    service = RiskService()
    service.ingest_window_result(_result("s1", "w1"), reference_timestamp=1.0)
    other = service.assess("s2", reference_timestamp=1.0)
    assert other.risk_score is None
    assert other.stream_id == "s2"


def test_validation_staleness_makes_assessment_provisional() -> None:
    service = RiskService()
    assessment = service.ingest_window_result(_result(), reference_timestamp=100.0)
    assert assessment.assessment_status is AssessmentStatus.INSUFFICIENT_EVIDENCE
    assert "STALE_EVIDENCE" in assessment.uncertainty_reasons


def test_history_snapshot_is_available_after_incremental_assessment() -> None:
    service = RiskService()
    service.ingest_window_result(_result(), reference_timestamp=1.0)
    snapshot = service.history_snapshot("s", now=1.0)
    assert snapshot.current is not None
    assert service.history_snapshot("other", now=1.0).current is None
