"""Versioned, privacy-safe contracts for Phase 8 risk intelligence."""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class EvidenceSource(StrEnum):
    PHASE4_SYNTHETIC = "phase4_synthetic_detection"
    PHASE5_SPEAKER = "phase5_speaker_verification"
    PHASE6_PROSODY = "phase6_prosody"
    PHASE7_STREAMING = "phase7_streaming"
    CONTEXT = "context"


class EvidenceStatus(StrEnum):
    COMPLETED = "COMPLETED"
    INCONCLUSIVE = "INCONCLUSIVE"
    UNAVAILABLE = "UNAVAILABLE"
    FAILED = "FAILED"
    OBSERVED = "OBSERVED"


class AssessmentStatus(StrEnum):
    ASSESSED = "ASSESSED"
    PROVISIONAL = "PROVISIONAL"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
    FAILED = "FAILED"


class EvidenceCompleteness(StrEnum):
    COMPLETE = "COMPLETE"
    PARTIAL = "PARTIAL"
    NONE = "NONE"


class RiskCategory(StrEnum):
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"
    UNKNOWN = "UNKNOWN"


class ContributionDirection(StrEnum):
    INCREASES = "INCREASES_CONCERN"
    DECREASES = "DECREASES_CONCERN"
    LIMITS = "LIMITS_CONFIDENCE"
    CONFLICTS = "CONFLICTS"


_FORBIDDEN_KEYS = {
    "audio",
    "audio_data",
    "waveform",
    "embedding",
    "embeddings",
    "raw_audio",
    "raw_transcript",
}


def _finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _safe(value: Any, *, key: str | None = None) -> Any:
    if key is not None and key.lower() in _FORBIDDEN_KEYS:
        raise ValueError(f"privacy-sensitive field is not allowed: {key}")
    if value is None or isinstance(value, (str, bool, int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("JSON values must be finite")
        return value
    if isinstance(value, dict):
        return {str(name): _safe(item, key=str(name)) for name, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(item) for item in value]
    raise TypeError(f"value of type {type(value).__name__} is not JSON-safe")


@dataclass(frozen=True, slots=True)
class EvidenceRecord:
    source: EvidenceSource
    evidence_type: str
    stream_id: str
    window_id: str | None
    observed_start_seconds: float | None
    observed_end_seconds: float | None
    event_timestamp: float
    status: EvidenceStatus
    original_result: dict[str, Any]
    quality: dict[str, Any] = field(default_factory=dict)
    processing: dict[str, Any] = field(default_factory=dict)
    model_id: str | None = None
    model_version: str | None = None
    evidence_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    schema_version: str = "1.0"

    def __post_init__(self) -> None:
        if not self.stream_id.strip() or not self.evidence_type.strip():
            raise ValueError("stream_id and evidence_type must be non-empty")
        _finite(self.event_timestamp, "event_timestamp")
        if self.observed_start_seconds is not None:
            _finite(self.observed_start_seconds, "observed_start_seconds")
        if self.observed_end_seconds is not None:
            _finite(self.observed_end_seconds, "observed_end_seconds")
        if (
            self.observed_start_seconds is not None
            and self.observed_end_seconds is not None
            and self.observed_end_seconds < self.observed_start_seconds
        ):
            raise ValueError("evidence end time cannot precede start time")
        if not self.evidence_id.strip() or not self.schema_version.strip():
            raise ValueError("evidence_id and schema_version must be non-empty")
        object.__setattr__(self, "original_result", _safe(self.original_result))
        object.__setattr__(self, "quality", _safe(self.quality))
        object.__setattr__(self, "processing", _safe(self.processing))

    @property
    def association_key(self) -> tuple[str, str | None]:
        return self.stream_id, self.window_id

    def as_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "schema_version": self.schema_version,
            "source": self.source.value,
            "evidence_type": self.evidence_type,
            "stream_id": self.stream_id,
            "window_id": self.window_id,
            "observed_start_seconds": self.observed_start_seconds,
            "observed_end_seconds": self.observed_end_seconds,
            "event_timestamp": self.event_timestamp,
            "status": self.status.value,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "original_result": self.original_result,
            "quality": self.quality,
            "processing": self.processing,
        }


@dataclass(frozen=True, slots=True)
class ContextInput:
    stream_id: str
    interaction_type: str | None = None
    claimed_speaker_role: str | None = None
    expected_speaker_role: str | None = None
    request_category: str | None = None
    urgency_indicator: bool | None = None
    secrecy_indicator: bool | None = None
    sensitive_information_requested: bool | None = None
    financial_action_requested: bool | None = None
    account_change_requested: bool | None = None
    communication_channel: str | None = None
    trusted_channel_status: str | None = None
    context_source: str | None = None
    context_timestamp: float | None = None

    def __post_init__(self) -> None:
        if not self.stream_id.strip():
            raise ValueError("context stream_id must be non-empty")
        if self.context_timestamp is not None:
            _finite(self.context_timestamp, "context_timestamp")

    def as_dict(self) -> dict[str, Any]:
        return {
            key: value
            for key, value in {
                "stream_id": self.stream_id,
                "interaction_type": self.interaction_type,
                "claimed_speaker_role": self.claimed_speaker_role,
                "expected_speaker_role": self.expected_speaker_role,
                "request_category": self.request_category,
                "urgency_indicator": self.urgency_indicator,
                "secrecy_indicator": self.secrecy_indicator,
                "sensitive_information_requested": self.sensitive_information_requested,
                "financial_action_requested": self.financial_action_requested,
                "account_change_requested": self.account_change_requested,
                "communication_channel": self.communication_channel,
                "trusted_channel_status": self.trusted_channel_status,
                "context_source": self.context_source,
                "context_timestamp": self.context_timestamp,
            }.items()
            if value is not None
        }


@dataclass(frozen=True, slots=True)
class ExplanationItem:
    reason_id: str
    reason_category: str
    description: str
    source_phase: EvidenceSource
    source_window_id: str | None
    observed_value: Any
    reliability: float | None
    contribution_direction: ContributionDirection

    def __post_init__(self) -> None:
        if not self.reason_id.strip() or not self.description.strip():
            raise ValueError("explanation reason_id and description are required")
        if self.reliability is not None and not 0.0 <= self.reliability <= 1.0:
            raise ValueError("explanation reliability must be within [0, 1]")
        object.__setattr__(self, "observed_value", _safe(self.observed_value))

    def as_dict(self) -> dict[str, Any]:
        return {
            "reason_id": self.reason_id,
            "reason_category": self.reason_category,
            "description": self.description,
            "source_phase": self.source_phase.value,
            "source_window_id": self.source_window_id,
            "observed_value": self.observed_value,
            "reliability": self.reliability,
            "contribution_direction": self.contribution_direction.value,
        }


@dataclass(frozen=True, slots=True)
class RiskAssessment:
    stream_id: str
    risk_score: float | None
    risk_category: RiskCategory
    assessment_status: AssessmentStatus
    calibration_status: str
    evidence_completeness: EvidenceCompleteness
    confidence: float | None
    evidence: dict[str, Any]
    contributing_factors: tuple[ExplanationItem, ...] = ()
    uncertainty_reasons: tuple[str, ...] = ()
    recommendation_hints: tuple[str, ...] = ()
    window_id: str | None = None
    assessment_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: float = field(default_factory=time.time)
    configuration_version: str = "1.0"

    def __post_init__(self) -> None:
        if not self.stream_id.strip():
            raise ValueError("assessment stream_id must be non-empty")
        if self.risk_score is not None and not 0.0 <= self.risk_score <= 100.0:
            raise ValueError("risk_score must be within [0, 100]")
        if self.confidence is not None and not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be within [0, 1]")
        _finite(self.created_at, "created_at")
        object.__setattr__(self, "evidence", _safe(self.evidence))

    def as_dict(self) -> dict[str, Any]:
        return {
            "assessment_id": self.assessment_id,
            "stream_id": self.stream_id,
            "window_id": self.window_id,
            "risk_score": self.risk_score,
            "risk_scale": "0-100",
            "risk_category": self.risk_category.value,
            "assessment_status": self.assessment_status.value,
            "calibration_status": self.calibration_status,
            "evidence_completeness": self.evidence_completeness.value,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "contributing_factors": [item.as_dict() for item in self.contributing_factors],
            "uncertainty_reasons": list(self.uncertainty_reasons),
            "recommendation_hints": list(self.recommendation_hints),
            "configuration_version": self.configuration_version,
            "created_at": self.created_at,
        }
