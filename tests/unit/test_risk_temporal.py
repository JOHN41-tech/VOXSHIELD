import pytest

from voxshield.risk.config import RiskConfig
from voxshield.risk.schemas import (
    AssessmentStatus,
    EvidenceCompleteness,
    RiskAssessment,
    RiskCategory,
)
from voxshield.risk.temporal import RiskHistory


def _assessment(window_id: str, score: float, created_at: float) -> RiskAssessment:
    return RiskAssessment(
        "s",
        score,
        RiskCategory.LOW,
        AssessmentStatus.PROVISIONAL,
        "UNCALIBRATED",
        EvidenceCompleteness.PARTIAL,
        0.5,
        {},
        window_id=window_id,
        created_at=created_at,
    )


def test_history_deduplicates_windows_and_uses_median_session_score() -> None:
    history = RiskHistory("s", RiskConfig(history_retention=3))
    assert history.add(_assessment("w1", 10.0, 1.0))
    assert not history.add(_assessment("w1", 90.0, 2.0))
    assert history.add(_assessment("w2", 50.0, 3.0))
    assert history.add(_assessment("w3", 30.0, 4.0))
    snapshot = history.snapshot(now=4.0)
    assert snapshot.session_score == 30.0
    assert snapshot.current.window_id == "w3"


def test_history_filters_stale_and_rejects_other_stream() -> None:
    history = RiskHistory("s", RiskConfig(max_evidence_age_seconds=5.0))
    history.add(_assessment("w1", 80.0, 1.0))
    with pytest.raises(ValueError):
        history.add(_assessment("w2", 50.0, 10.0).__class__(
            "other", 50.0, RiskCategory.MODERATE, AssessmentStatus.PROVISIONAL,
            "UNCALIBRATED", EvidenceCompleteness.PARTIAL, 0.5, {}, window_id="w2", created_at=10.0,
        ))
    assert history.snapshot(now=10.0).session_score is None
