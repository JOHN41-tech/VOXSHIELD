"""Calibration interfaces for Phase 8 risk scores."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class CalibrationStatus(StrEnum):
    UNCALIBRATED = "UNCALIBRATED"
    CALIBRATED = "CALIBRATED"
    NOT_AVAILABLE = "NOT_AVAILABLE"


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    score: float
    status: CalibrationStatus
    method: str
    note: str


class RiskCalibrator:
    """Interface for future fitted calibration; baseline remains uncalibrated."""

    status = CalibrationStatus.NOT_AVAILABLE

    def calibrate(self, score: float) -> CalibrationResult:
        raise NotImplementedError


class UncalibratedRiskCalibrator(RiskCalibrator):
    """Preserve the rule score and make its non-probabilistic meaning explicit."""

    status = CalibrationStatus.UNCALIBRATED

    def calibrate(self, score: float) -> CalibrationResult:
        if not 0.0 <= score <= 100.0:
            raise ValueError("risk score must be within [0, 100]")
        return CalibrationResult(
            score,
            self.status,
            "none",
            "No representative labeled risk dataset is configured; score is not a probability.",
        )
