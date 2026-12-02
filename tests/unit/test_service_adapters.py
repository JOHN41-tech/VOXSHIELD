import numpy as np

from voxshield.models.interface import SegmentScore
from voxshield.speaker.schemas import Decision, QualityStatus
from voxshield.streaming.contracts import AnalysisWindow, ServiceStatus
from voxshield.streaming.service_adapters import (
    AdapterBundle,
    analyze_window,
    run_speaker_verification,
    run_synthetic_detector,
)


class Detector:
    model_version = "test-v1"

    def score_segments(self, features):
        assert len(features) == 1
        return [SegmentScore(0, 0.25, self.model_version)]


class Verification:
    def verify(self, *, audio, speaker_profile_id, sample_rate):
        assert speaker_profile_id == "profile"
        assert sample_rate == 16_000
        return type(
            "Result",
            (),
            {
                "decision": Decision.MATCH,
                "similarity_score": 0.9,
                "quality_status": QualityStatus.ACCEPTABLE,
                "profile_version": 2,
            },
        )()


def window() -> AnalysisWindow:
    return AnalysisWindow("s", "w", 0.0, 3.0, np.ones(48_000, dtype=np.float32), 0, 14)


def test_unconfigured_detector_is_explicitly_unavailable() -> None:
    result = run_synthetic_detector(window(), None)
    assert result.status is ServiceStatus.UNAVAILABLE
    assert result.error == "NOT_CONFIGURED"


def test_services_keep_independent_results() -> None:
    synthetic, verification, prosody = analyze_window(
        window(), AdapterBundle(Detector(), Verification(), "profile")
    )
    assert synthetic.status is ServiceStatus.COMPLETED
    assert verification.status is ServiceStatus.COMPLETED
    assert prosody.status in (ServiceStatus.COMPLETED, ServiceStatus.INCONCLUSIVE, ServiceStatus.FAILED)
    assert synthetic.value["synthetic_probability"] == 0.25
    assert verification.value["decision"] == Decision.MATCH.value


def test_verification_requires_explicit_profile() -> None:
    result = run_speaker_verification(window(), Verification(), None)
    assert result.status is ServiceStatus.INCONCLUSIVE
    assert result.error == "PROFILE_ID_REQUIRED"
