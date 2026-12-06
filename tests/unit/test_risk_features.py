from voxshield.risk.config import RiskConfig
from voxshield.risk.context_engine import ContextEngine
from voxshield.risk.feature_builder import FeatureBuilder
from voxshield.risk.reliability import ReliabilityAssessor
from voxshield.risk.schemas import ContextInput, EvidenceRecord, EvidenceSource, EvidenceStatus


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


def test_config_rejects_unordered_thresholds() -> None:
    try:
        RiskConfig(low_max=50.0, moderate_max=40.0)
    except ValueError as exc:
        assert "thresholds" in str(exc)
    else:
        raise AssertionError("invalid thresholds were accepted")


def test_feature_builder_preserves_uncalibrated_score_semantics():
    synthetic = _record(
        EvidenceSource.PHASE4_SYNTHETIC,
        {"synthetic_probability": 0.8},
        "synthetic",
    )
    speaker = _record(
        EvidenceSource.PHASE5_SPEAKER,
        {"decision": "MATCH", "similarity_score": 0.9},
        "speaker",
    )
    records = (synthetic, speaker)
    reliability = tuple(ReliabilityAssessor().assess(record) for record in records)
    features = FeatureBuilder().build(records, reliability, stream_id="s", window_id="w")
    assert features.synthetic_score == 0.8
    assert features.speaker_signal == -1.0
    assert features.contradiction
    assert "prosody_analysis" in features.missing_sources


def test_context_contributes_only_from_explicit_indicators() -> None:
    indicators = ContextEngine().analyze(ContextInput("s", financial_action_requested=True))
    features = FeatureBuilder().build([], [], indicators, stream_id="s")
    assert features.context_signal > 0.0
    assert features.available_sources == ("context",)
