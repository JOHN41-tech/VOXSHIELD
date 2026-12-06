"""Collect and associate Phase 4-7 evidence without fusing it prematurely."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from voxshield.risk.schemas import EvidenceRecord, EvidenceSource, EvidenceStatus
from voxshield.streaming.contracts import ServiceResult, StreamEvent, WindowAnalysisResult


@dataclass(slots=True)
class EvidenceCollector:
    """Bounded-by-caller evidence store keyed by stream and analysis window."""

    _records: list[EvidenceRecord] = field(default_factory=list)
    _seen_result_keys: set[tuple[str, str, EvidenceSource]] = field(default_factory=set)
    _seen_event_ids: set[str] = field(default_factory=set)

    @property
    def records(self) -> tuple[EvidenceRecord, ...]:
        return tuple(self._records)

    def collect_window_result(self, result: WindowAnalysisResult) -> tuple[EvidenceRecord, ...]:
        """Convert one streaming result into independent evidence records."""
        window = result.window
        services = (
            (EvidenceSource.PHASE4_SYNTHETIC, result.synthetic_detection),
            (EvidenceSource.PHASE5_SPEAKER, result.speaker_verification),
            (EvidenceSource.PHASE6_PROSODY, result.prosody_analysis),
        )
        added: list[EvidenceRecord] = []
        for source, service_result in services:
            key = (window.stream_id, window.window_id, source)
            if key in self._seen_result_keys:
                continue
            record = self._from_service_result(window, source, service_result)
            self._seen_result_keys.add(key)
            self._records.append(record)
            added.append(record)
        return tuple(added)

    def collect_event(self, event: StreamEvent) -> EvidenceRecord | None:
        """Convert a Phase 7 diagnostic event into metadata evidence once."""
        if event.event_id in self._seen_event_ids:
            return None
        self._seen_event_ids.add(event.event_id)
        record = EvidenceRecord(
            source=EvidenceSource.PHASE7_STREAMING,
            evidence_type=event.event_type.value,
            stream_id=event.stream_id,
            window_id=event.window_id,
            observed_start_seconds=None,
            observed_end_seconds=None,
            event_timestamp=event.created_monotonic,
            status=EvidenceStatus.OBSERVED,
            original_result=dict(event.payload),
            processing={"event_id": event.event_id},
        )
        self._records.append(record)
        return record

    def for_stream(self, stream_id: str) -> tuple[EvidenceRecord, ...]:
        return tuple(record for record in self._records if record.stream_id == stream_id)

    def for_window(self, stream_id: str, window_id: str) -> tuple[EvidenceRecord, ...]:
        return tuple(
            record
            for record in self._records
            if record.stream_id == stream_id and record.window_id == window_id
        )

    @staticmethod
    def _from_service_result(
        window: Any, source: EvidenceSource, result: ServiceResult
    ) -> EvidenceRecord:
        service_name = result.service
        model_version = None
        quality: dict[str, Any] = {}
        if result.value is not None:
            model_version = result.value.get("model_version")
            if "quality_status" in result.value:
                quality["quality_status"] = result.value["quality_status"]
            if "warnings" in result.value:
                quality["warnings"] = result.value["warnings"]
        return EvidenceRecord(
            source=source,
            evidence_type=service_name,
            stream_id=window.stream_id,
            window_id=window.window_id,
            observed_start_seconds=window.start_seconds,
            observed_end_seconds=window.end_seconds,
            event_timestamp=window.end_seconds,
            status=EvidenceStatus(result.status.value),
            original_result=result.as_dict(),
            quality=quality,
            processing={
                "latency_ms": result.latency_ms,
                "window_contains_gap": window.contains_gap,
                "window_is_final": window.is_final,
            },
            model_version=model_version,
        )
