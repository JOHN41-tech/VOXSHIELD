import numpy as np

from voxshield.audio.vad import SpeechMask
from voxshield.streaming.contracts import EventType
from voxshield.streaming.vad_controller import VadController


class FakeVad:
    def __init__(self, speech: bool) -> None:
        self.speech = speech

    def detect(self, samples: np.ndarray, sample_rate: int) -> SpeechMask:
        assert sample_rate == 16_000
        return SpeechMask(
            is_speech=np.array([self.speech]),
            speech_ratio=float(self.speech),
            speech_seconds=float(self.speech),
            n_frames=1,
            frame_seconds=1.0,
            hop_seconds=1.0,
            threshold_dbfs=-40.0,
        )


def test_vad_emits_only_real_state_transitions() -> None:
    controller = VadController("s", FakeVad(True), 16_000)
    observation, events = controller.process(np.zeros(16_000), timestamp_seconds=0.0)
    assert observation.usable and [event.event_type for event in events] == [EventType.SPEECH_STARTED]
    observation, events = controller.process(np.zeros(16_000), timestamp_seconds=1.0)
    assert observation.speech_active and events == []


def test_gap_ends_speech_and_is_not_reported_as_silence() -> None:
    controller = VadController("s", FakeVad(True), 16_000)
    controller.process(np.zeros(16_000), timestamp_seconds=0.0)
    observation, events = controller.process(np.zeros(16_000), timestamp_seconds=1.0, gap=True)
    assert observation.gap and not observation.usable
    assert [event.event_type for event in events] == [EventType.SPEECH_ENDED]
