"""Source-specific reliability assessment for Phase 8 evidence."""

from __future__ import annotations

from dataclasses import dataclass

from voxshield.risk.schemas import EvidenceRecord, EvidenceSource, EvidenceStatus


@dataclass(frozen=True, slots=True)
class ReliabilityAssessment:
    evidence_id: str
    source: EvidenceSource
    reliability: float
    usable: bool
    factors: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()


class ReliabilityAssessor:
    """Use documented bounded heuristics; reliability is not a probability."""

    def assess(self, record: EvidenceRecord) -> ReliabilityAssessment:
        if record.status is not EvidenceStatus.COMPLETED and record.source not in {
            EvidenceSource.PHASE7_STREAMING,
            EvidenceSource.CONTEXT,
        }:
            return self._limited(record, 0.0, "service_status_not_completed")
        if record.source is EvidenceSource.PHASE4_SYNTHETIC:
            return self._synthetic(record)
        if record.source is EvidenceSource.PHASE5_SPEAKER:
            return self._speaker(record)
        if record.source is EvidenceSource.PHASE6_PROSODY:
            return self._prosody(record)
        if record.source is EvidenceSource.PHASE7_STREAMING:
            return self._streaming(record)
        return self._limited(record, 0.7, "structured_context_supplied")

    @staticmethod
    def _synthetic(record: EvidenceRecord) -> ReliabilityAssessment:
        reliability = 0.7
        factors = ["detector_completed"]
        limitations: list[str] = ["detector_score_semantics_may_be_uncalibrated"]
        quality = record.quality.get("quality_status")
        if quality in {"INCONCLUSIVE", "INSUFFICIENT"}:
            reliability *= 0.4
            limitations.append("audio_quality_inconclusive")
        else:
            factors.append("quality_available")
        return ReliabilityAssessment(
            record.evidence_id,
            record.source,
            reliability,
            reliability > 0.0,
            tuple(factors),
            tuple(limitations),
        )

    @staticmethod
    def _speaker(record: EvidenceRecord) -> ReliabilityAssessment:
        value = record.original_result.get("value")
        if not isinstance(value, dict) or value.get("decision") not in {"MATCH", "NON_MATCH"}:
            return ReliabilityAssessment(
                record.evidence_id,
                record.source,
                0.0,
                False,
                (),
                ("verification_inconclusive_or_missing",),
            )
        reliability = 0.75
        factors = ["verification_decision_available"]
        limitations: list[str] = []
        similarity = value.get("similarity_score")
        threshold = value.get("threshold")
        if isinstance(similarity, (int, float)) and isinstance(threshold, (int, float)):
            margin = abs(float(similarity) - float(threshold))
            reliability *= min(1.0, 0.5 + margin / 0.25)
            factors.append("threshold_margin_available")
        else:
            limitations.append("threshold_margin_unavailable")
        if value.get("quality_status") not in {None, "ACCEPTABLE"}:
            reliability *= 0.5
            limitations.append("verification_quality_not_acceptable")
        return ReliabilityAssessment(
            record.evidence_id,
            record.source,
            reliability,
            True,
            tuple(factors),
            tuple(limitations),
        )

    @staticmethod
    def _prosody(record: EvidenceRecord) -> ReliabilityAssessment:
        value = record.original_result.get("value")
        if not isinstance(value, dict):
            return ReliabilityAssessment(
                record.evidence_id,
                record.source,
                0.0,
                False,
                (),
                ("prosody_result_missing",),
            )
        baseline = value.get("baseline_comparison", {})
        baseline_status = baseline.get("status") if isinstance(baseline, dict) else None
        reliability = 0.65 if baseline_status == "COMPARED" else 0.45
        limitations = ["behavioral_deviation_is_not_identity_proof"]
        warnings = value.get("warnings", [])
        if warnings:
            reliability *= 0.6
            limitations.append("prosody_warnings_present")
        return ReliabilityAssessment(
            record.evidence_id,
            record.source,
            reliability,
            True,
            ("features_available",),
            tuple(limitations),
        )

    @staticmethod
    def _streaming(record: EvidenceRecord) -> ReliabilityAssessment:
        if record.evidence_type in {"AUDIO_GAP_DETECTED", "WINDOW_DROPPED", "STREAM_DEGRADED"}:
            return ReliabilityAssessment(
                record.evidence_id,
                record.source,
                1.0,
                True,
                (),
                ("stream_completeness_reduced",),
            )
        if record.evidence_type == "ANALYSIS_COMPLETED":
            return ReliabilityAssessment(
                record.evidence_id,
                record.source,
                0.8,
                True,
                ("analysis_completed",),
                (),
            )
        return ReliabilityAssessment(
            record.evidence_id,
            record.source,
            0.7,
            True,
            ("stream_event_observed",),
            (),
        )

    @staticmethod
    def _limited(
        record: EvidenceRecord, reliability: float, limitation: str
    ) -> ReliabilityAssessment:
        return ReliabilityAssessment(
            record.evidence_id,
            record.source,
            reliability,
            reliability > 0.0,
            (),
            (limitation,),
        )
