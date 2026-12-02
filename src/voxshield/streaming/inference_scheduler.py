"""Bounded asynchronous scheduling for complete streaming analysis windows."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

from voxshield.streaming.config import BackpressurePolicy, StreamingConfig
from voxshield.streaming.contracts import (
    AnalysisWindow,
    ServiceResult,
    ServiceStatus,
    WindowAnalysisResult,
)
from voxshield.streaming.service_adapters import AdapterBundle, analyze_window


@dataclass(frozen=True, slots=True)
class SchedulerStats:
    submitted: int
    completed: int
    dropped: int
    timed_out: int
    failed: int
    queue_depth: int


class InferenceScheduler:
    """Run window analysis with a hard queue bound and cooperative shutdown."""

    def __init__(
        self,
        config: StreamingConfig,
        bundle: AdapterBundle,
        *,
        analyzer: Callable[
            [AnalysisWindow, AdapterBundle], tuple[ServiceResult, ServiceResult, ServiceResult]
        ] = analyze_window,
    ) -> None:
        self.config = config
        self.bundle = bundle
        self.analyzer = analyzer
        self._pending: deque[AnalysisWindow] = deque()
        self._condition = asyncio.Condition()
        self._workers: list[asyncio.Task[None]] = []
        self._results: asyncio.Queue[WindowAnalysisResult] = asyncio.Queue()
        self._started = False
        self._stopping = False
        self._submitted = 0
        self._completed = 0
        self._dropped = 0
        self._timed_out = 0
        self._failed = 0

    @property
    def stats(self) -> SchedulerStats:
        return SchedulerStats(
            self._submitted,
            self._completed,
            self._dropped,
            self._timed_out,
            self._failed,
            len(self._pending),
        )

    async def start(self) -> None:
        if self._started:
            return
        self._stopping = False
        self._started = True
        self._workers = [
            asyncio.create_task(self._worker()) for _ in range(self.config.worker_count)
        ]

    async def submit(self, window: AnalysisWindow) -> bool:
        if not self._started or self._stopping:
            return False
        async with self._condition:
            if len(self._pending) >= self.config.max_queue_size:
                self._dropped += 1
                if self.config.backpressure_policy is BackpressurePolicy.DROP_NEWEST:
                    return False
                self._pending.popleft()
            self._pending.append(window)
            self._submitted += 1
            self._condition.notify()
            return True

    async def get_result(self) -> WindowAnalysisResult:
        return await self._results.get()

    def drain_results(self) -> list[WindowAnalysisResult]:
        """Return results already completed without waiting for new work."""
        drained: list[WindowAnalysisResult] = []
        while not self._results.empty():
            drained.append(self._results.get_nowait())
        return drained

    async def stop(self) -> None:
        if not self._started:
            return
        self._stopping = True
        async with self._condition:
            self._condition.notify_all()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        self._started = False
        self._pending.clear()

    async def _next_window(self) -> AnalysisWindow | None:
        async with self._condition:
            while not self._pending and not self._stopping:
                await self._condition.wait()
            if not self._pending:
                return None
            return self._pending.popleft()

    async def _worker(self) -> None:
        while True:
            window = await self._next_window()
            if window is None:
                return
            started = time.perf_counter()
            try:
                synthetic, verification, prosody = await asyncio.wait_for(
                    asyncio.to_thread(self.analyzer, window, self.bundle),
                    timeout=self.config.inference_timeout_seconds,
                )
                quality = (
                    "COMPLETED"
                    if all(
                        result.status in (ServiceStatus.COMPLETED, ServiceStatus.UNAVAILABLE)
                        for result in (synthetic, verification, prosody)
                    )
                    else "INCONCLUSIVE"
                )
                result = WindowAnalysisResult(
                    window=window,
                    synthetic_detection=synthetic,
                    speaker_verification=verification,
                    prosody_analysis=prosody,
                    processing_latency_ms=(time.perf_counter() - started) * 1000.0,
                    quality_status=quality,
                )
                self._completed += 1
            except TimeoutError:
                self._timed_out += 1
                result = self._failure_result(window, "TIMEOUT", started)
            except Exception as exc:
                self._failed += 1
                result = self._failure_result(window, type(exc).__name__, started)
            await self._results.put(result)

    def _failure_result(
        self, window: AnalysisWindow, error: str, started: float
    ) -> WindowAnalysisResult:
        unavailable = ServiceResult("synthetic_detection", ServiceStatus.FAILED, error=error)
        verification = ServiceResult("speaker_verification", ServiceStatus.FAILED, error=error)
        prosody = ServiceResult("prosody_analysis", ServiceStatus.FAILED, error=error)
        return WindowAnalysisResult(
            window=window,
            synthetic_detection=unavailable,
            speaker_verification=verification,
            prosody_analysis=prosody,
            processing_latency_ms=(time.perf_counter() - started) * 1000.0,
            quality_status="FAILED",
        )
