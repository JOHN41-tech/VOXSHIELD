from voxshield.risk.evidence_validator import EvidenceValidator
from voxshield.risk.reliability import ReliabilityAssessor
from voxshield.risk.schemas import EvidenceRecord, EvidenceSource, EvidenceStatus


def _record(source=EvidenceSource.PHASE4_SYNTHETIC, result=None, status=EvidenceStatus.COMPLETED):
    return EvidenceRecord(
        source,
        "service",
        "s",
        "w",
        0.0,
        1.0,
        100.0,
        status,
        result or {"value": {"synthetic_probability": 0.8}},
    )


def test_validator_rejects_invalid_detector_score_without_zeroing_it() -> None:
    result = EvidenceValidator().validate(
        [_record(result={"value": {"synthetic_probability": 2.0}})], stream_id="s"
    )
    assert result.valid_records == ()
    assert result.issues[0].code == "INVALID_SYNTHETIC_SCORE"


def test_validator_rejects_stale_and_foreign_records() -> None:
    stale = _record()
    foreign = EvidenceRecord(
        EvidenceSource.PHASE4_SYNTHETIC,
        "service",
        "other",
        "w",
        0.0,
        1.0,
        100.0,
        EvidenceStatus.COMPLETED,
        {"value": {"synthetic_probability": 0.2}},
    )
    result = EvidenceValidator(max_age_seconds=10).validate(
        [stale, foreign], stream_id="s", reference_timestamp=200.0
    )
    assert {issue.code for issue in result.issues} == {"STALE_EVIDENCE", "STREAM_MISMATCH"}


def test_reliability_does_not_make_inconclusive_verification_positive() -> None:
    record = _record(
        EvidenceSource.PHASE5_SPEAKER,
        {"value": {"decision": "INCONCLUSIVE", "similarity_score": None}},
        EvidenceStatus.INCONCLUSIVE,
    )
    assessment = ReliabilityAssessor().assess(record)
    assert assessment.reliability == 0.0
    assert not assessment.usable


def test_reliability_marks_synthetic_score_as_uncalibrated_limitation() -> None:
    assessment = ReliabilityAssessor().assess(_record())
    assert assessment.usable
    assert "detector_score_semantics_may_be_uncalibrated" in assessment.limitations
