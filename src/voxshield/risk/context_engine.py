"""Structured context analysis for Phase 8; no transcript or intent invention."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from voxshield.risk.schemas import ContextInput, EvidenceSource


@dataclass(frozen=True, slots=True)
class ContextIndicator:
    indicator_id: str
    description: str
    source: EvidenceSource
    observed_value: Any
    reliability: float
    relevance: float
    timestamp: float | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "indicator_id": self.indicator_id,
            "description": self.description,
            "source": self.source.value,
            "observed_value": self.observed_value,
            "reliability": self.reliability,
            "relevance": self.relevance,
            "timestamp": self.timestamp,
        }


class ContextEngine:
    """Apply transparent rules only to values explicitly provided by a caller."""

    def analyze(self, context: ContextInput) -> tuple[ContextIndicator, ...]:
        indicators: list[ContextIndicator] = []
        rules = (
            (
                "FINANCIAL_ACTION_REQUESTED",
                context.financial_action_requested,
                "The interaction includes an explicitly supplied financial-action request.",
                0.70,
            ),
            (
                "SENSITIVE_INFORMATION_REQUESTED",
                context.sensitive_information_requested,
                "The interaction includes an explicitly supplied sensitive-information request.",
                0.70,
            ),
            (
                "ACCOUNT_CHANGE_REQUESTED",
                context.account_change_requested,
                "The interaction includes an explicitly supplied account-change request.",
                0.65,
            ),
            (
                "URGENCY_INDICATOR",
                context.urgency_indicator,
                "The authorized context contains an urgency indicator.",
                0.40,
            ),
            (
                "SECRECY_INDICATOR",
                context.secrecy_indicator,
                "The authorized context contains a secrecy indicator.",
                0.55,
            ),
        )
        for indicator_id, observed, description, relevance in rules:
            if observed is True:
                indicators.append(
                    ContextIndicator(
                        indicator_id,
                        description,
                        EvidenceSource.CONTEXT,
                        observed,
                        reliability=0.8 if context.context_source else 0.6,
                        relevance=relevance,
                        timestamp=context.context_timestamp,
                    )
                )
        if (
            context.claimed_speaker_role
            and context.expected_speaker_role
            and context.claimed_speaker_role != context.expected_speaker_role
        ):
            indicators.append(
                ContextIndicator(
                    "CLAIMED_EXPECTED_ROLE_MISMATCH",
                    "The supplied claimed role differs from the supplied expected role.",
                    EvidenceSource.CONTEXT,
                    {
                        "claimed_role": context.claimed_speaker_role,
                        "expected_role": context.expected_speaker_role,
                    },
                    reliability=0.8 if context.context_source else 0.6,
                    relevance=0.75,
                    timestamp=context.context_timestamp,
                )
            )
        return tuple(indicators)
