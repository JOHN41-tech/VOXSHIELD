import numpy as np
import pytest
import soundfile as sf

from voxshield.streaming.audio_sources import replay_audio
from voxshield.streaming.config import StreamingConfig


def test_replay_yields_deterministic_chunks(tmp_path) -> None:
    path = tmp_path / "sample.wav"
    sf.write(path, np.ones(16_000, dtype=np.float32), 16_000)
    config = StreamingConfig(chunk_duration_seconds=0.2)
    chunks = list(replay_audio(path, "s", config, realtime=False))
    assert len(chunks) == 5
    assert [chunk.sequence_number for chunk in chunks] == list(range(5))
    assert [chunk.timestamp_monotonic for chunk in chunks] == [0.0, 0.2, 0.4, 0.6, 0.8]
    assert all(chunk.audio_data.size == 3_200 for chunk in chunks)


def test_replay_rejects_noncanonical_rate(tmp_path) -> None:
    path = tmp_path / "sample.wav"
    sf.write(path, np.ones(8_000, dtype=np.float32), 8_000)
    with pytest.raises(ValueError, match="sample rate"):
        list(replay_audio(path, "s", StreamingConfig(), realtime=False))
