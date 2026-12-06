"""Validated, versioned configuration for the Phase 8 risk engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class RiskConfig:
    version: str = "1.0-provisional"
    synthetic_positive_threshold: float = 0.75
    synthetic_negative_threshold: float = 0.25
    low_max: float = 24.0
    moderate_max: float = 49.0
    high_max: float = 74.0
    synthetic_weight: float = 35.0
    speaker_weight: float = 30.0
    prosody_weight: float = 20.0
    context_weight: float = 15.0
    min_reliability: float = 0.25
    max_evidence_age_seconds: float = 30.0
    history_retention: int = 64
    overlap_similarity_seconds: float = 1.5

    def __post_init__(self) -> None:
        if not self.version.strip():
            raise ValueError("risk configuration version must be non-empty")
        for name in (
            "synthetic_positive_threshold",
            "synthetic_negative_threshold",
            "min_reliability",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be within [0, 1]")
        if self.synthetic_negative_threshold >= self.synthetic_positive_threshold:
            raise ValueError("synthetic negative threshold must be below positive threshold")
        if not self.low_max < self.moderate_max < self.high_max <= 100.0:
            raise ValueError("risk thresholds must be strictly ordered within [0, 100]")
        weights = (
            self.synthetic_weight,
            self.speaker_weight,
            self.prosody_weight,
            self.context_weight,
        )
        if any(weight < 0.0 for weight in weights) or sum(weights) <= 0.0:
            raise ValueError("risk source weights must be non-negative and non-zero")
        if self.max_evidence_age_seconds <= 0.0 or self.history_retention <= 0:
            raise ValueError("freshness and retention settings must be positive")
        if self.overlap_similarity_seconds < 0.0:
            raise ValueError("overlap similarity duration cannot be negative")

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> RiskConfig:
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown risk configuration keys: {sorted(unknown)}")
        return cls(**values)
