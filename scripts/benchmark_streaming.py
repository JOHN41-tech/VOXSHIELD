#!/usr/bin/env python3
"""Measure bounded scheduler throughput without invoking model predictions."""

from __future__ import annotations

import argparse
import asyncio
import time

import numpy as np

from voxshield.streaming.config import StreamingConfig
from voxshield.streaming.contracts import AnalysisWindow, ServiceResult, ServiceStatus
from voxshield.streaming.inference_scheduler import InferenceScheduler
from voxshield.streaming.metrics import StreamingMetrics
from voxshield.streaming.service_adapters import AdapterBundle


def infrastructure_analyzer(window, bundle):
    del bundle
    result = ServiceResult(
        "benchmark", ServiceStatus.COMPLETED, value={"window_id": window.window_id}
    )
    return result, result, result


def make_window(index: int) -> AnalysisWindow:
    return AnalysisWindow(
        "benchmark",
        f"window-{index}",
        index * 0.75,
        index * 0.75 + 3.0,
        np.zeros(48_000, dtype=np.float32),
        index,
        index,
    )


async def run(count: int) -> dict[str, float | int | None]:
    config = StreamingConfig(max_queue_size=8, worker_count=2)
    scheduler = InferenceScheduler(config, AdapterBundle(), analyzer=infrastructure_analyzer)
    metrics = StreamingMetrics()
    started = time.perf_counter()
    await scheduler.start()
    for index in range(count):
        metrics.record_window_created()
        if not await scheduler.submit(make_window(index)):
            metrics.record_drop()
    await scheduler.stop()
    elapsed = time.perf_counter() - started
    for result in scheduler.drain_results():
        metrics.record_window_completed(result.processing_latency_ms)
    return {**metrics.snapshot(max(elapsed, 1e-9)), "queue_depth": scheduler.stats.queue_depth}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", type=int, default=32)
    args = parser.parse_args()
    print(asyncio.run(run(args.windows)))
