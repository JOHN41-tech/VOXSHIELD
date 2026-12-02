import pytest

from voxshield.streaming.metrics import StreamingMetrics


def test_metrics_snapshot_and_reset() -> None:
    metrics = StreamingMetrics()
    metrics.record_chunk()
    metrics.record_window_created()
    metrics.record_window_completed(10.0)
    metrics.record_window_completed(20.0)
    metrics.record_drop()
    metrics.record_gap()
    snapshot = metrics.snapshot(2.0)
    assert snapshot["chunks_received"] == 1
    assert snapshot["windows_completed"] == 2
    assert snapshot["throughput_windows_per_second"] == 1.0
    assert snapshot["latency_p50_ms"] == 15.0
    assert snapshot["windows_dropped"] == 1
    assert snapshot["gaps_detected"] == 1
    metrics.reset()
    assert metrics.snapshot(1.0)["windows_completed"] == 0


def test_metrics_reject_non_positive_elapsed_time() -> None:
    with pytest.raises(ValueError):
        StreamingMetrics().snapshot(0.0)
