import asyncio

import numpy as np

from voxshield.streaming.config import BackpressurePolicy, StreamingConfig
from voxshield.streaming.contracts import AnalysisWindow, ServiceResult, ServiceStatus
from voxshield.streaming.inference_scheduler import InferenceScheduler


def _window(index: int) -> AnalysisWindow:
    return AnalysisWindow("s", f"w{index}", float(index), float(index + 1), np.ones(16_000), index, index)


def _config(**kwargs) -> StreamingConfig:
    return StreamingConfig(
        analysis_window_seconds=1.0,
        hop_seconds=0.5,
        max_buffer_seconds=2.0,
        **kwargs,
    )


def _successful(window, bundle):
    del bundle
    value = ServiceResult("test", ServiceStatus.COMPLETED, value={"window": window.window_id})
    return value, value, value


async def _run_backpressure() -> None:
    scheduler = InferenceScheduler(
        _config(max_queue_size=1, worker_count=1, backpressure_policy=BackpressurePolicy.DROP_NEWEST),
        bundle=None,
    )
    # Use a synchronous slow function so the worker remains occupied.
    def slow(window, bundle):
        import time
        time.sleep(0.05)
        return _successful(window, bundle)
    scheduler.analyzer = slow
    await scheduler.start()
    assert await scheduler.submit(_window(0))
    await asyncio.sleep(0.01)
    assert await scheduler.submit(_window(1))
    assert not await scheduler.submit(_window(2))
    await scheduler.stop()
    assert scheduler.stats.dropped == 1


def test_bounded_queue_drop_newest() -> None:
    asyncio.run(_run_backpressure())


def test_scheduler_delivers_independent_result() -> None:
    async def run() -> None:
        scheduler = InferenceScheduler(_config(), None, analyzer=_successful)
        await scheduler.start()
        assert await scheduler.submit(_window(0))
        result = await asyncio.wait_for(scheduler.get_result(), 1.0)
        await scheduler.stop()
        assert result.quality_status == "COMPLETED"
        assert result.synthetic_detection.status is ServiceStatus.COMPLETED

    asyncio.run(run())
