"""Public Phase 8 orchestration service and Phase 9 handoff boundary."""

from __future__ import annotations

from dataclasses import dataclass, field

from voxshield.risk.config import RiskConfig
from voxshield.risk.context_engine import ContextEngine, ContextIndicator
from voxshield.risk.evidence_collector import EvidenceCollector
from voxshield.risk.evidence_validator import EvidenceValidator
from voxshield.risk.feature_builder import FeatureBuilder
from voxshield.risk.fusion_engine import BaselineFusionEngine
from voxshield.risk.reliability import ReliabilityAssessor
from voxshield.risk.schemas import ContextInput, RiskAssessment
from voxshield.risk.temporal import RiskHistory, TemporalSnapshot
from voxshield.streaming.contracts import StreamEvent, WindowAnalysisResult


@dataclass(slots=True)
class RiskService:
    """Coordinate risk intelligence while leaving policy decisions to Phase 9."""

    config: RiskConfig = field(default_factory=RiskConfig)
    collector: EvidenceCollector = field(default_factory=EvidenceCollector)
    context_engine: ContextEngine = field(default_factory=ContextEngine)
    reliability_assessor: ReliabilityAssessor = field(default_factory=ReliabilityAssessor)
    _contexts: dict[str, tuple[ContextIndicator, ...]] = field(default_factory=dict)
    _histories: dict[str, RiskHistory] = field(default_factory=dict)
    validator: EvidenceValidator = field(init=False)
    features: FeatureBuilder = field(init=False)
    fusion: BaselineFusionEngine = field(init=False)

    def __post_init__(self) -> None:
        self.validator = EvidenceValidator(max_age_seconds=self.config.max_evidence_age_seconds)
        self.features = FeatureBuilder(self.config)
        self.fusion = BaselineFusionEngine(self.config)

    def add_context(self, context: ContextInput) -> tuple[ContextIndicator, ...]:
        indicators = self.context_engine.analyze(context)
        self._contexts[context.stream_id] = indicators
        return indicators

    def ingest_window_result(
        self,
        result: WindowAnalysisResult,
        *,
        reference_timestamp: float | None = None,
    ) -> RiskAssessment:
        self.collector.collect_window_result(result)
        return self.assess(
            result.window.stream_id,
            window_id=result.window.window_id,
            reference_timestamp=reference_timestamp,
        )

    def ingest_event(
        self,
        event: StreamEvent,
        *,
        reference_timestamp: float | None = None,
    ) -> RiskAssessment | None:
        self.collector.collect_event(event)
        if event.window_id is None:
            return None
        return self.assess(
            event.stream_id,
            window_id=event.window_id,
            reference_timestamp=reference_timestamp,
        )

    def assess(
        self,
        stream_id: str,
        *,
        window_id: str | None = None,
        reference_timestamp: float | None = None,
    ) -> RiskAssessment:
        records = self.collector.for_stream(stream_id)
        validation = self.validator.validate(
            records,
            stream_id=stream_id,
            reference_timestamp=reference_timestamp,
        )
        reliabilities = tuple(
            self.reliability_assessor.assess(record) for record in validation.valid_records
        )
        indicators = self._contexts.get(stream_id, ())
        features = self.features.build(
            validation.valid_records,
            reliabilities,
            indicators,
            stream_id=stream_id,
            window_id=window_id,
        )
        assessment = self.fusion.assess(features)
        if validation.issues:
            assessment = self._with_validation_uncertainty(assessment, validation.issues)
        history = self._histories.setdefault(stream_id, RiskHistory(stream_id, self.config))
        history.add(assessment)
        return assessment

    def history_snapshot(self, stream_id: str, *, now: float) -> TemporalSnapshot:
        history = self._histories.setdefault(stream_id, RiskHistory(stream_id, self.config))
        return history.snapshot(now=now)

    @staticmethod
    def _with_validation_uncertainty(assessment: RiskAssessment, issues) -> RiskAssessment:
        reasons = tuple(
            dict.fromkeys(
                (*assessment.uncertainty_reasons, *(issue.code for issue in issues))
            )
        )
        status = assessment.assessment_status
        if assessment.risk_score is not None and status.value == "ASSESSED":
            from voxshield.risk.schemas import AssessmentStatus

            status = AssessmentStatus.PROVISIONAL
        return RiskAssessment(
            stream_id=assessment.stream_id,
            window_id=assessment.window_id,
            risk_score=assessment.risk_score,
            risk_category=assessment.risk_category,
            assessment_status=status,
            calibration_status=assessment.calibration_status,
            evidence_completeness=assessment.evidence_completeness,
            confidence=assessment.confidence,
            evidence=assessment.evidence,
            contributing_factors=assessment.contributing_factors,
            uncertainty_reasons=reasons,
            recommendation_hints=assessment.recommendation_hints,
            assessment_id=assessment.assessment_id,
            created_at=assessment.created_at,
            configuration_version=assessment.configuration_version,
        )
