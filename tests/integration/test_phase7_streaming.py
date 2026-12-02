import asyncio

import numpy as np

from voxshield.streaming.audio_sources import replay_audio
from voxshield.streaming.config import StreamingConfig
from voxshield.streaming.contracts import ServiceResult, ServiceStatus
from voxshield.streaming.stream_manager import StreamManager


def _config() -> StreamingConfig:
    return StreamingConfig(
        chunk_duration_seconds=0.5,
        analysis_window_seconds=1.0,
        hop_seconds=0.5,
        max_buffer_seconds=3.0,
        max_queue_size=4,
        result_retention=8,
        replay_realtime=False,
    )


def _analyzer(window, bundle):
    del bundle
    return (
        ServiceResult("synthetic_detection", ServiceStatus.UNAVAILABLE, error="MODEL_UNAVAILABLE"),
        ServiceResult("speaker_verification", ServiceStatus.INCONCLUSIVE, error="PROFILE_ID_REQUIRED"),
        ServiceResult("prosody_analysis", ServiceStatus.COMPLETED, value={"window": window.window_id}),
    )


def test_replay_ingestion_generates_multiple_windows_and_separate_results(tmp_path) -> None:
    import soundfile as sf

    path = tmp_path / "replay.wav"
    sf.write(path, np.ones(48_000, dtype=np.float32), 16_000)

    async def run() -> None:
        config = _config()
        manager = StreamManager(config)
        session = manager.create("replay")
        session.scheduler.analyzer = _analyzer
        await session.start()
        for chunk in replay_audio(path, "replay", config, realtime=False):
            await session.ingest(chunk)
        await session.stop()
        results = session.events.results()
        assert len(results) >= 3
        assert all(result.synthetic_detection.status is ServiceStatus.UNAVAILABLE for result in results)
        assert all(result.speaker_verification.status is ServiceStatus.INCONCLUSIVE for result in results)
        assert all(result.prosody_analysis.status is ServiceStatus.COMPLETED for result in results)
        assert session.buffer.stats.buffered_samples == 0

    asyncio.run(run())


def test_gap_is_recorded_and_does_not_create_fabricated_analysis() -> None:
    async def run() -> None:
        from voxshield.streaming.contracts import AudioChunk

        config = _config()
        session = StreamManager(config).create("gap")
        session.scheduler.analyzer = _analyzer
        await session.start()
        for sequence, timestamp in ((0, 0.0), (2, 1.0), (3, 1.5)):
            chunk = AudioChunk(
                "gap", sequence, timestamp, 16_000, 1,
                np.ones(8_000, dtype=np.float32), 0.5,
            )
            await session.ingest(chunk)
        await session.stop()
        gap_events = [event for event in session.events.events() if event.event_type.value == "AUDIO_GAP_DETECTED"]
        assert len(gap_events) == 1
        assert all(result.window.contains_gap is False for result in session.events.results())

    asyncio.run(run())
