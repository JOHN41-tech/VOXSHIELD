"""Temporal aggregation for repeated Phase 7 risk assessments."""

from __future__ import annotations

import statistics
from collections import deque
from dataclasses import dataclass

from voxshield.risk.config import RiskConfig
from voxshield.risk.schemas import RiskAssessment, RiskCategory


@dataclass(frozen=True, slots=True)
class TemporalSnapshot:
    current: RiskAssessment | None
    recent: tuple[RiskAssessment, ...]
    session_score: float | None
    session_category: RiskCategory


class RiskHistory:
    """Retain a bounded, stream-isolated history and avoid duplicate windows."""

    def __init__(self, stream_id: str, config: RiskConfig | None = None) -> None:
        if not stream_id.strip():
            raise ValueError("stream_id must be non-empty")
        self.stream_id = stream_id
        self.config = config or RiskConfig()
        self._items: deque[RiskAssessment] = deque(maxlen=self.config.history_retention)
        self._window_ids: set[str] = set()

    @property
    def assessments(self) -> tuple[RiskAssessment, ...]:
        return tuple(self._items)

    def add(self, assessment: RiskAssessment) -> bool:
        if assessment.stream_id != self.stream_id:
            raise ValueError("assessment belongs to a different stream")
        if assessment.window_id is not None and assessment.window_id in self._window_ids:
            return False
        self._items.append(assessment)
        if assessment.window_id is not None:
            self._window_ids.add(assessment.window_id)
        while len(self._window_ids) > len(self._items):
            self._window_ids = {
                item.window_id for item in self._items if item.window_id is not None
            }
        return True

    def snapshot(self, *, now: float, include_stale: bool = False) -> TemporalSnapshot:
        ordered = tuple(sorted(self._items, key=lambda item: item.created_at))
        recent = ordered
        if not include_stale:
            recent = tuple(
                item
                for item in ordered
                if now - item.created_at <= self.config.max_evidence_age_seconds
            )
        scored = [item.risk_score for item in recent if item.risk_score is not None]
        session_score = None if not scored else round(statistics.median(scored), 2)
        category = RiskCategory.UNKNOWN if session_score is None else self._category(session_score)
        return TemporalSnapshot(
            current=ordered[-1] if ordered else None,
            recent=recent,
            session_score=session_score,
            session_category=category,
        )

    def clear(self) -> None:
        self._items.clear()
        self._window_ids.clear()

    def _category(self, score: float) -> RiskCategory:
        if score <= self.config.low_max:
            return RiskCategory.LOW
        if score <= self.config.moderate_max:
            return RiskCategory.MODERATE
        if score <= self.config.high_max:
            return RiskCategory.HIGH
        return RiskCategory.CRITICAL
