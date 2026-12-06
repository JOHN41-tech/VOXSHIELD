"""Deterministic, evidence-traceable explanation helpers."""

from __future__ import annotations

from voxshield.risk.feature_builder import NormalizedFeatures
from voxshield.risk.schemas import (
    ContributionDirection,
    EvidenceSource,
    ExplanationItem,
)


class ExplanationEngine:
    """Generate limitation explanations only from observed feature state."""

    def limitations(self, features: NormalizedFeatures) -> tuple[ExplanationItem, ...]:
        items: list[ExplanationItem] = []
        for source in features.missing_sources:
            items.append(
                ExplanationItem(
                    f"MISSING_{source.upper()}",
                    "uncertainty",
                    f"No usable {source.replace('_', ' ')} evidence was available.",
                    self._source(source),
                    features.window_id,
                    None,
                    None,
                    ContributionDirection.LIMITS,
                )
            )
        if features.streaming_gap:
            items.append(
                ExplanationItem(
                    "STREAMING_COMPLETENESS",
                    "uncertainty",
                    "Audio continuity or analysis-window completeness was reduced.",
                    EvidenceSource.PHASE7_STREAMING,
                    features.window_id,
                    True,
                    1.0,
                    ContributionDirection.LIMITS,
                )
            )
        if features.contradiction:
            items.append(
                ExplanationItem(
                    "AUDIO_EVIDENCE_CONFLICT",
                    "uncertainty",
                    "Available synthetic and speaker-identity evidence is contradictory.",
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
        return tuple(items)

    @staticmethod
    def _source(name: str) -> EvidenceSource:
        return {
            "synthetic_detection": EvidenceSource.PHASE4_SYNTHETIC,
            "speaker_verification": EvidenceSource.PHASE5_SPEAKER,
            "prosody_analysis": EvidenceSource.PHASE6_PROSODY,
            "context": EvidenceSource.CONTEXT,
        }.get(name, EvidenceSource.PHASE7_STREAMING)
