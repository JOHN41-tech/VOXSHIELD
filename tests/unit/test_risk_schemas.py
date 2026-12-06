import math

import pytest

from voxshield.risk.schemas import (
    AssessmentStatus,
    ContextInput,
    EvidenceRecord,
    EvidenceSource,
    EvidenceStatus,
    RiskAssessment,
    RiskCategory,
)


def _evidence(**kwargs) -> EvidenceRecord:
    values = {
        "source": EvidenceSource.PHASE4_SYNTHETIC,
        "evidence_type": "synthetic_detection",
        "stream_id": "stream-1",
        "window_id": "window-1",
        "observed_start_seconds": 0.0,
        "observed_end_seconds": 3.0,
        "event_timestamp": 10.0,
        "status": EvidenceStatus.COMPLETED,
        "original_result": {"synthetic_probability": 0.8},
    }
    values.update(kwargs)
    return EvidenceRecord(**values)


def test_evidence_preserves_source_and_association() -> None:
    record = _evidence()
    assert record.association_key == ("stream-1", "window-1")
    assert record.as_dict()["original_result"] == {"synthetic_probability": 0.8}


def test_evidence_rejects_non_finite_time_and_private_payloads() -> None:
    with pytest.raises(ValueError, match="finite"):
        _evidence(event_timestamp=math.nan)
    with pytest.raises(ValueError, match="privacy-sensitive"):
        _evidence(original_result={"embedding": [0.1, 0.2]})


def test_assessment_does_not_allow_invalid_score_or_confidence() -> None:
    with pytest.raises(ValueError, match="risk_score"):
        RiskAssessment("s", 101.0, RiskCategory.HIGH, AssessmentStatus.ASSESSED, "UNCALIBRATED", None, None, {})
    with pytest.raises(ValueError, match="confidence"):
        RiskAssessment("s", 40.0, RiskCategory.MODERATE, AssessmentStatus.ASSESSED, "UNCALIBRATED", None, 2.0, {})


def test_context_keeps_unknown_fields_unknown() -> None:
    context = ContextInput("s", financial_action_requested=None, context_source="operator")
    assert context.as_dict() == {"stream_id": "s", "context_source": "operator"}
