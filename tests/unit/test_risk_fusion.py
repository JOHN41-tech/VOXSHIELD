from voxshield.risk.feature_builder import FeatureBuilder
from voxshield.risk.fusion_engine import BaselineFusionEngine
from voxshield.risk.reliability import ReliabilityAssessor
from voxshield.risk.schemas import (
    AssessmentStatus,
    EvidenceRecord,
    EvidenceSource,
    EvidenceStatus,
    RiskCategory,
)


def _record(source, value, evidence_id):
    return EvidenceRecord(
        source,
        source.value,
        "s",
        "w",
        0.0,
        1.0,
        1.0,
        EvidenceStatus.COMPLETED,
        {"value": value},
        evidence_id=evidence_id,
    )


def _features(*records):
    reliability = tuple(ReliabilityAssessor().assess(record) for record in records)
    return FeatureBuilder().build(records, reliability, stream_id="s", window_id="w")


def test_no_usable_evidence_is_not_low_risk() -> None:
    assessment = BaselineFusionEngine().assess(_features())
    assert assessment.assessment_status is AssessmentStatus.INSUFFICIENT_EVIDENCE
    assert assessment.risk_category is RiskCategory.UNKNOWN
    assert assessment.risk_score is None


def test_fusion_keeps_source_contributions_separate_and_provisional_when_partial() -> None:
    synthetic = _record(EvidenceSource.PHASE4_SYNTHETIC, {"synthetic_probability": 0.9}, "synth")
    assessment = BaselineFusionEngine().assess(_features(synthetic))
    assert assessment.risk_score is not None
    assert assessment.assessment_status is AssessmentStatus.PROVISIONAL
    assert assessment.calibration_status == "UNCALIBRATED"
    assert any(item.reason_id == "SYNTHETIC_EVIDENCE" for item in assessment.contributing_factors)
    assert any(item.reason_id == "MISSING_SPEAKER_VERIFICATION" for item in assessment.contributing_factors)


def test_conflicting_synthetic_and_matching_speaker_is_explicit() -> None:
    synthetic = _record(EvidenceSource.PHASE4_SYNTHETIC, {"synthetic_probability": 0.9}, "synth")
    speaker = _record(
        EvidenceSource.PHASE5_SPEAKER,
        {"decision": "MATCH", "similarity_score": 0.9},
        "speaker",
    )
    assessment = BaselineFusionEngine().assess(_features(synthetic, speaker))
    assert assessment.assessment_status is AssessmentStatus.CONFLICTING_EVIDENCE
    assert "contradictory_audio_evidence" in assessment.uncertainty_reasons
    assert any(item.reason_id == "AUDIO_EVIDENCE_CONFLICT" for item in assessment.contributing_factors)
