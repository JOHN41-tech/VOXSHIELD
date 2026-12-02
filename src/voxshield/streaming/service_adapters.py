"""Adapters that invoke the existing Phase 4-6 services independently."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from voxshield.audio.features import compute_log_mel
from voxshield.config import AudioConfig
from voxshield.errors import ModelUnavailableError
from voxshield.models.interface import SynthSpeechDetector
from voxshield.prosody.analysis_service import analyze_prosody
from voxshield.prosody.schema import AnalysisStatus
from voxshield.speaker.schemas import Decision
from voxshield.speaker.verification import VerificationService
from voxshield.streaming.contracts import AnalysisWindow, ServiceResult, ServiceStatus


@dataclass(frozen=True, slots=True)
class AdapterBundle:
    """Configured service dependencies; all fields are optional by design."""

    detector: SynthSpeechDetector | None = None
    verification: VerificationService | None = None
    speaker_profile_id: str | None = None
    baseline_id: str | None = None


def _failed(service: str, started: float, exc: Exception) -> ServiceResult:
    return ServiceResult(
        service,
        ServiceStatus.FAILED,
        error=type(exc).__name__,
        latency_ms=(time.perf_counter() - started) * 1000.0,
    )


def run_synthetic_detector(
    window: AnalysisWindow,
    detector: SynthSpeechDetector | None,
    *,
    audio_config: AudioConfig | None = None,
) -> ServiceResult:
    started = time.perf_counter()
    if detector is None:
        return ServiceResult(
            "synthetic_detection", ServiceStatus.UNAVAILABLE, error="NOT_CONFIGURED"
        )
    try:
        features = compute_log_mel(window.audio, (audio_config or AudioConfig()).features)
        scores = detector.score_segments([features])
        if len(scores) != 1:
            return ServiceResult(
                "synthetic_detection",
                ServiceStatus.FAILED,
                error="INVALID_RESULT_COUNT",
                latency_ms=(time.perf_counter() - started) * 1000.0,
            )
        score = scores[0]
        return ServiceResult(
            "synthetic_detection",
            ServiceStatus.COMPLETED,
            value={
                "synthetic_probability": score.synthetic_probability,
                "model_version": score.model_version,
                "segment_index": score.index,
            },
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )
    except ModelUnavailableError:
        return ServiceResult(
            "synthetic_detection",
            ServiceStatus.UNAVAILABLE,
            error="MODEL_UNAVAILABLE",
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )
    except Exception as exc:
        return _failed("synthetic_detection", started, exc)


def run_speaker_verification(
    window: AnalysisWindow,
    service: VerificationService | None,
    speaker_profile_id: str | None,
) -> ServiceResult:
    started = time.perf_counter()
    if service is None:
        return ServiceResult(
            "speaker_verification", ServiceStatus.UNAVAILABLE, error="NOT_CONFIGURED"
        )
    if not speaker_profile_id:
        return ServiceResult(
            "speaker_verification", ServiceStatus.INCONCLUSIVE, error="PROFILE_ID_REQUIRED"
        )
    try:
        result = service.verify(
            audio=np.asarray(window.audio, dtype=np.float32),
            speaker_profile_id=speaker_profile_id,
            sample_rate=16_000,
        )
        status = (
            ServiceStatus.COMPLETED
            if result.decision in (Decision.MATCH, Decision.NON_MATCH)
            else ServiceStatus.INCONCLUSIVE
        )
        return ServiceResult(
            "speaker_verification",
            status,
            value={
                "decision": result.decision.value,
                "similarity_score": result.similarity_score,
                "quality_status": result.quality_status.value,
                "profile_version": result.profile_version,
            },
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )
    except Exception as exc:
        return _failed("speaker_verification", started, exc)


def run_prosody_analysis(
    window: AnalysisWindow,
    *,
    speaker_profile_id: str | None = None,
    baseline_id: str | None = None,
) -> ServiceResult:
    started = time.perf_counter()
    try:
        result = analyze_prosody(
            np.asarray(window.audio, dtype=np.float32),
            16_000,
            speaker_profile_id=speaker_profile_id,
            baseline_id=baseline_id,
        )
        status = (
            ServiceStatus.COMPLETED
            if result.status is AnalysisStatus.COMPLETED
            else ServiceStatus.INCONCLUSIVE
            if result.status is AnalysisStatus.INCONCLUSIVE
            else ServiceStatus.FAILED
        )
        value: dict[str, Any] = result.as_dict()
        return ServiceResult(
            "prosody_analysis",
            status,
            value=value,
            error=result.error,
            latency_ms=(time.perf_counter() - started) * 1000.0,
        )
    except Exception as exc:
        return _failed("prosody_analysis", started, exc)


def analyze_window(
    window: AnalysisWindow, bundle: AdapterBundle
) -> tuple[ServiceResult, ServiceResult, ServiceResult]:
    """Run all services independently; one failure cannot suppress the others."""
    synthetic = run_synthetic_detector(window, bundle.detector)
    verification = run_speaker_verification(
        window, bundle.verification, bundle.speaker_profile_id
    )
    prosody = run_prosody_analysis(
        window,
        speaker_profile_id=bundle.speaker_profile_id,
        baseline_id=bundle.baseline_id,
    )
    return synthetic, verification, prosody
