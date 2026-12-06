"""Validation gates for risk evidence before reliability or fusion."""

from __future__ import annotations

import math
from dataclasses import dataclass

from voxshield.risk.schemas import EvidenceRecord, EvidenceSource, EvidenceStatus


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    evidence_id: str
    code: str
    message: str
    blocking: bool = True


@dataclass(frozen=True, slots=True)
class ValidationResult:
    valid_records: tuple[EvidenceRecord, ...]
    issues: tuple[ValidationIssue, ...]

    @property
    def has_blocking_errors(self) -> bool:
        return any(issue.blocking for issue in self.issues)


class EvidenceValidator:
    """Validate evidence without converting invalid values into safe scores."""

    def __init__(self, *, max_age_seconds: float | None = None) -> None:
        if max_age_seconds is not None and max_age_seconds <= 0:
            raise ValueError("max_age_seconds must be positive")
        self.max_age_seconds = max_age_seconds

    def validate(
        self,
        records: tuple[EvidenceRecord, ...] | list[EvidenceRecord],
        *,
        stream_id: str,
        reference_timestamp: float | None = None,
    ) -> ValidationResult:
        if not stream_id.strip():
            raise ValueError("stream_id must be non-empty")
        issues: list[ValidationIssue] = []
        valid: list[EvidenceRecord] = []
        seen_ids: set[str] = set()
        for record in records:
            record_issues = self._validate_record(
                record, stream_id, reference_timestamp, seen_ids
            )
            issues.extend(record_issues)
            if not any(issue.blocking for issue in record_issues):
                valid.append(record)
            seen_ids.add(record.evidence_id)
        return ValidationResult(tuple(valid), tuple(issues))

    def _validate_record(
        self,
        record: EvidenceRecord,
        stream_id: str,
        reference_timestamp: float | None,
        seen_ids: set[str],
    ) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        def issue(code: str, message: str, blocking: bool = True) -> None:
            issues.append(ValidationIssue(record.evidence_id, code, message, blocking))

        if record.evidence_id in seen_ids:
            issue("DUPLICATE_EVIDENCE", "evidence ID was already supplied")
        if record.stream_id != stream_id:
            issue("STREAM_MISMATCH", "evidence belongs to a different stream")
        if self.max_age_seconds is not None and reference_timestamp is not None:
            age = reference_timestamp - record.event_timestamp
            if age > self.max_age_seconds:
                issue("STALE_EVIDENCE", "evidence is older than the configured freshness limit")
            elif age < -self.max_age_seconds:
                issue("FUTURE_EVIDENCE", "evidence timestamp is unexpectedly in the future")
        if record.source is EvidenceSource.PHASE4_SYNTHETIC:
            self._validate_synthetic(record, issue)
        elif record.source is EvidenceSource.PHASE5_SPEAKER:
            self._validate_speaker(record, issue)
        elif record.source is EvidenceSource.PHASE6_PROSODY:
            self._validate_prosody(record, issue)
        return issues

    @staticmethod
    def _validate_synthetic(record: EvidenceRecord, issue) -> None:
        value = record.original_result.get("value")
        if record.status is EvidenceStatus.COMPLETED:
            score = value.get("synthetic_probability") if isinstance(value, dict) else None
            if not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                issue("INVALID_SYNTHETIC_SCORE", "completed detector result lacks a finite score")
            elif not 0.0 <= float(score) <= 1.0:
                issue("INVALID_SYNTHETIC_SCORE", "synthetic score is outside [0, 1]")

    @staticmethod
    def _validate_speaker(record: EvidenceRecord, issue) -> None:
        value = record.original_result.get("value")
        if not isinstance(value, dict):
            return
        score = value.get("similarity_score")
        if score is not None and (not isinstance(score, (int, float)) or not -1.0 <= score <= 1.0):
            issue("INVALID_SIMILARITY", "speaker similarity must be within [-1, 1]")

    @staticmethod
    def _validate_prosody(record: EvidenceRecord, issue) -> None:
        if record.status is EvidenceStatus.COMPLETED and not isinstance(
            record.original_result.get("value"), dict
        ):
            issue("INVALID_PROSODY_RESULT", "completed prosody result must contain a mapping")
