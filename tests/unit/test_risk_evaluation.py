import pytest

from voxshield.risk.evaluation import evaluate_scores


def test_evaluation_without_labels_is_not_available() -> None:
    report = evaluate_scores([], [])
    assert report.status == "NOT_AVAILABLE"
    assert report.count == 0


def test_evaluation_metrics_use_explicit_binary_labels() -> None:
    report = evaluate_scores([90.0, 80.0, 10.0, 20.0], [1, 0, 1, 0])
    assert report.status == "EVALUATED"
    assert report.metrics["accuracy"] == 0.5
    assert report.metrics["precision"] == 0.5


def test_evaluation_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        evaluate_scores([20.0], [0, 1])
    with pytest.raises(ValueError):
        evaluate_scores([120.0], [1])
