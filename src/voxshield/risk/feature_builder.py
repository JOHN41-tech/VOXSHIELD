"""Build transparent, non-calibrated fusion inputs from validated evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from voxshield.risk.config import RiskConfig
from voxshield.risk.context_engine import ContextIndicator
from voxshield.risk.reliability import ReliabilityAssessment
from voxshield.risk.schemas import EvidenceRecord, EvidenceSource, EvidenceStatus


@dataclass(frozen=True, slots=True)
class NormalizedFeatures:
    stream_id: str
    window_id: str | None
    synthetic_score: float | None
    synthetic_reliability: float
    speaker_signal: float | None
    speaker_reliability: float
    prosody_signal: float | None
    prosody_reliability: float
    context_signal: float
    context_reliability: float
    streaming_gap: bool
    available_sources: tuple[str, ...]
    missing_sources: tuple[str, ...]
    contradiction: bool
    source_records: tuple[EvidenceRecord, ...]
    context_indicators: tuple[ContextIndicator, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "stream_id": self.stream_id,
            "window_id": self.window_id,
            "synthetic_score": self.synthetic_score,
            "synthetic_score_semantics": "detector_output_not_assumed_calibrated_probability",
            "synthetic_reliability": self.synthetic_reliability,
            "speaker_signal": self.speaker_signal,
            "speaker_reliability": self.speaker_reliability,
            "prosody_signal": self.prosody_signal,
            "prosody_reliability": self.prosody_reliability,
            "context_signal": self.context_signal,
            "context_reliability": self.context_reliability,
            "streaming_gap": self.streaming_gap,
            "available_sources": list(self.available_sources),
            "missing_sources": list(self.missing_sources),
            "contradiction": self.contradiction,
        }


class FeatureBuilder:
    """Convert validated evidence into bounded source-specific signals."""

    def __init__(self, config: RiskConfig | None = None) -> None:
        self.config = config or RiskConfig()

    def build(
        self,
        records: tuple[EvidenceRecord, ...] | list[EvidenceRecord],
        reliability: tuple[ReliabilityAssessment, ...] | list[ReliabilityAssessment],
        context: tuple[ContextIndicator, ...] = (),
        *,
        stream_id: str,
        window_id: str | None = None,
    ) -> NormalizedFeatures:
        by_id = {item.evidence_id: item for item in reliability}
        selected = [item for item in records if item.stream_id == stream_id]
        synthetic_score: float | None = None
        synthetic_reliability = 0.0
        speaker_signal: float | None = None
        speaker_reliability = 0.0
        prosody_signal: float | None = None
        prosody_reliability = 0.0
        streaming_gap = False
        available: set[str] = set()
        for record in selected:
            if window_id is not None and record.window_id not in {window_id, None}:
                continue
            assessed = by_id.get(record.evidence_id)
            if (
                assessed is None
                or not assessed.usable
                or assessed.reliability < self.config.min_reliability
            ):
                continue
            if record.source is EvidenceSource.PHASE4_SYNTHETIC:
                score = record.original_result.get("value", {}).get("synthetic_probability")
                if isinstance(score, (int, float)):
                    synthetic_score = float(score)
                    synthetic_reliability = assessed.reliability
                    available.add("synthetic_detection")
            elif record.source is EvidenceSource.PHASE5_SPEAKER:
                decision = record.original_result.get("value", {}).get("decision")
                if decision == "NON_MATCH":
                    speaker_signal = 1.0
                elif decision == "MATCH":
                    speaker_signal = -1.0
                if speaker_signal is not None:
                    speaker_reliability = assessed.reliability
                    available.add("speaker_verification")
            elif record.source is EvidenceSource.PHASE6_PROSODY:
                value = record.original_result.get("value", {})
                if record.status is EvidenceStatus.COMPLETED and isinstance(value, dict):
                    deviations = value.get("feature_deviations", [])
                    prosody_signal = min(1.0, len(deviations) / 5.0)
                    prosody_reliability = assessed.reliability
                    available.add("prosody_analysis")
            elif record.source is EvidenceSource.PHASE7_STREAMING:
                if record.evidence_type in {
                    "AUDIO_GAP_DETECTED",
                    "WINDOW_DROPPED",
                    "STREAM_DEGRADED",
                }:
                    streaming_gap = True
        context_signal = min(1.0, sum(item.relevance * item.reliability for item in context))
        context_reliability = max((item.reliability for item in context), default=0.0)
        if context:
            available.add("context")
        expected = {"synthetic_detection", "speaker_verification", "prosody_analysis"}
        return NormalizedFeatures(
            stream_id,
            window_id,
            synthetic_score,
            synthetic_reliability,
            speaker_signal,
            speaker_reliability,
            prosody_signal,
            prosody_reliability,
            context_signal,
            context_reliability,
            streaming_gap,
            tuple(sorted(available)),
            tuple(sorted(expected - available)),
            synthetic_score is not None and speaker_signal == -1.0,
            tuple(selected),
            tuple(context),
        )
