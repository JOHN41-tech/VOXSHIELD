"""Interpretable, provisional evidence fusion for Phase 8."""

from __future__ import annotations

from dataclasses import dataclass

from voxshield.risk.config import RiskConfig
from voxshield.risk.feature_builder import NormalizedFeatures
from voxshield.risk.schemas import (
    AssessmentStatus,
    ContributionDirection,
    EvidenceCompleteness,
    EvidenceSource,
    ExplanationItem,
    RiskAssessment,
    RiskCategory,
)


@dataclass(frozen=True, slots=True)
class FusionContribution:
    source: str
    raw_signal: float
    reliability: float
    score_delta: float
    direction: ContributionDirection
    reason: str

    def as_dict(self) -> dict[str, object]:
        return {
            "source": self.source,
            "raw_signal": self.raw_signal,
            "reliability": self.reliability,
            "score_delta": self.score_delta,
            "direction": self.direction.value,
            "reason": self.reason,
        }


class BaselineFusionEngine:
    """Fuse distinct evidence categories without averaging unlike scores."""

    def __init__(self, config: RiskConfig | None = None) -> None:
        self.config = config or RiskConfig()

    def assess(self, features: NormalizedFeatures) -> RiskAssessment:
        contributions: list[FusionContribution] = []
        explanations: list[ExplanationItem] = []
        score = 20.0
        if features.synthetic_score is not None:
            signal = self._synthetic_signal(features.synthetic_score)
            delta = self.config.synthetic_weight * signal * features.synthetic_reliability
            direction = (
                ContributionDirection.INCREASES
                if delta >= 0
                else ContributionDirection.DECREASES
            )
            contributions.append(
                FusionContribution(
                    "synthetic_detection",
                    features.synthetic_score,
                    features.synthetic_reliability,
                    delta,
                    direction,
                    "Detector output was mapped as an uncalibrated reference signal.",
                )
            )
            explanations.append(
                ExplanationItem(
                    "SYNTHETIC_EVIDENCE",
                    "synthetic_detection",
                    "The synthetic-voice detector contributed an uncalibrated reference signal.",
                    EvidenceSource.PHASE4_SYNTHETIC,
                    features.window_id,
                    features.synthetic_score,
                    features.synthetic_reliability,
                    direction,
                )
            )
        if features.speaker_signal is not None:
            delta = (
                self.config.speaker_weight
                * features.speaker_signal
                * features.speaker_reliability
            )
            direction = (
                ContributionDirection.INCREASES
                if delta > 0
                else ContributionDirection.DECREASES
            )
            explanations.append(
                ExplanationItem(
                    "SPEAKER_VERIFICATION",
                    "speaker_identity",
                    "Speaker verification returned a decision that contributes "
                    "to the reference assessment.",
                    EvidenceSource.PHASE5_SPEAKER,
                    features.window_id,
                    features.speaker_signal,
                    features.speaker_reliability,
                    direction,
                )
            )
            contributions.append(
                FusionContribution(
                    "speaker_verification",
                    features.speaker_signal,
                    features.speaker_reliability,
                    delta,
                    direction,
                    "Verification decision mapped separately from synthetic evidence.",
                )
            )
        if features.prosody_signal is not None:
            delta = (
                self.config.prosody_weight
                * features.prosody_signal
                * features.prosody_reliability
            )
            contributions.append(
                FusionContribution(
                    "prosody_analysis",
                    features.prosody_signal,
                    features.prosody_reliability,
                    delta,
                    ContributionDirection.INCREASES,
                    "Behavioral deviation contributes supporting evidence only.",
                )
            )
            explanations.append(
                ExplanationItem(
                    "PROSODY_DEVIATION",
                    "prosody",
                    "Observed behavioral deviation contributes supporting evidence, "
                    "not identity proof.",
                    EvidenceSource.PHASE6_PROSODY,
                    features.window_id,
                    features.prosody_signal,
                    features.prosody_reliability,
                    ContributionDirection.INCREASES,
                )
            )
        if features.context_signal > 0.0:
            delta = (
                self.config.context_weight
                * features.context_signal
                * features.context_reliability
            )
            contributions.append(
                FusionContribution(
                    "context",
                    features.context_signal,
                    features.context_reliability,
                    delta,
                    ContributionDirection.INCREASES,
                    "Structured context is supporting evidence, not proof of impersonation.",
                )
            )
            for indicator in features.context_indicators:
                explanations.append(
                    ExplanationItem(
                        indicator.indicator_id,
                        "context",
                        indicator.description,
                        EvidenceSource.CONTEXT,
                        features.window_id,
                        indicator.observed_value,
                        indicator.reliability,
                        ContributionDirection.INCREASES,
                    )
                )
        score = max(0.0, min(100.0, score + sum(item.score_delta for item in contributions)))
        contradiction = self._is_contradictory(features)
        if contradiction:
            explanations.append(
                ExplanationItem(
                    "CONTRADICTORY_AUDIO_EVIDENCE",
                    "uncertainty",
                    "Synthetic and speaker-identity evidence point in different directions.",
                    EvidenceSource.PHASE4_SYNTHETIC,
                    features.window_id,
                    {
                        "synthetic_score": features.synthetic_score,
                        "speaker_signal": features.speaker_signal,
                    },
                    min(features.synthetic_reliability, features.speaker_reliability),
                    ContributionDirection.CONFLICTS,
                )
            )
        usable_count = len(features.available_sources)
        if usable_count == 0:
            status = AssessmentStatus.INSUFFICIENT_EVIDENCE
            category = RiskCategory.UNKNOWN
            score_value: float | None = None
            completeness = EvidenceCompleteness.NONE
        else:
            status = AssessmentStatus.CONFLICTING_EVIDENCE if contradiction else (
                AssessmentStatus.PROVISIONAL
                if len(features.missing_sources) > 0 or features.streaming_gap
                else AssessmentStatus.ASSESSED
            )
            category = self._category(score)
            score_value = score
            completeness = (
                EvidenceCompleteness.COMPLETE
                if not features.missing_sources and not features.streaming_gap
                else EvidenceCompleteness.PARTIAL
            )
        confidence = self._confidence(features, usable_count, contradiction)
        uncertainty = list(features.missing_sources)
        if features.streaming_gap:
            uncertainty.append("streaming_gap_or_dropped_window")
        if contradiction:
            uncertainty.append("contradictory_audio_evidence")
        return RiskAssessment(
            stream_id=features.stream_id,
            window_id=features.window_id,
            risk_score=score_value,
            risk_category=category,
            assessment_status=status,
            calibration_status="UNCALIBRATED",
            evidence_completeness=completeness,
            confidence=confidence,
            evidence={
                "features": features.as_dict(),
                "source_records": [record.as_dict() for record in features.source_records],
                "context_indicators": [item.as_dict() for item in features.context_indicators],
                "contributions": [item.as_dict() for item in contributions],
            },
            contributing_factors=tuple(explanations),
            uncertainty_reasons=tuple(dict.fromkeys(uncertainty)),
            recommendation_hints=self._hints(features, status),
            configuration_version=self.config.version,
        )

    def _synthetic_signal(self, score: float) -> float:
        if score >= self.config.synthetic_positive_threshold:
            return (score - 0.5) * 2.0
        if score <= self.config.synthetic_negative_threshold:
            return -((0.5 - score) * 2.0)
        return 0.0

    def _category(self, score: float) -> RiskCategory:
        if score <= self.config.low_max:
            return RiskCategory.LOW
        if score <= self.config.moderate_max:
            return RiskCategory.MODERATE
        if score <= self.config.high_max:
            return RiskCategory.HIGH
        return RiskCategory.CRITICAL

    @staticmethod
    def _is_contradictory(features: NormalizedFeatures) -> bool:
        return (
            features.synthetic_score is not None
            and features.speaker_signal is not None
            and (
                (features.synthetic_score >= 0.75 and features.speaker_signal < 0)
                or (features.synthetic_score <= 0.25 and features.speaker_signal > 0)
            )
        )

    @staticmethod
    def _confidence(features: NormalizedFeatures, count: int, contradiction: bool) -> float | None:
        if count == 0:
            return None
        reliabilities = [
            value
            for value in (
                features.synthetic_reliability,
                features.speaker_reliability,
                features.prosody_reliability,
                features.context_reliability,
            )
            if value > 0.0
        ]
        coverage = min(1.0, count / 4.0)
        confidence = coverage * (sum(reliabilities) / len(reliabilities))
        if contradiction:
            confidence *= 0.5
        if features.streaming_gap:
            confidence *= 0.7
        return round(max(0.0, min(1.0, confidence)), 4)

    @staticmethod
    def _hints(features: NormalizedFeatures, status: AssessmentStatus) -> tuple[str, ...]:
        if status is AssessmentStatus.INSUFFICIENT_EVIDENCE:
            return ("collect_more_audio_evidence",)
        hints: list[str] = []
        if features.speaker_signal == 1.0:
            hints.append("request_independent_identity_verification")
        if features.context_signal > 0.0:
            hints.append("verify_sensitive_request_through_a_trusted_channel")
        if status is AssessmentStatus.CONFLICTING_EVIDENCE:
            hints.append("continue_monitoring_until_evidence_resolves")
        return tuple(hints)
