"""Evaluation utilities that never infer unsupported risk labels."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    status: str
    count: int
    metrics: dict[str, float]
    note: str

    def as_dict(self) -> dict[str, object]:
        return {
            "status": self.status,
            "count": self.count,
            "metrics": dict(self.metrics),
            "note": self.note,
        }


def evaluate_scores(scores: list[float], labels: list[int]) -> EvaluationReport:
    """Evaluate [0,100] scores against explicit binary risk labels."""
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have equal length")
    if not scores:
        return EvaluationReport("NOT_AVAILABLE", 0, {}, "No labeled risk examples were supplied.")
    if any(not 0.0 <= score <= 100.0 for score in scores):
        raise ValueError("scores must be within [0, 100]")
    if any(label not in {0, 1} for label in labels):
        raise ValueError("labels must be binary 0 or 1")
    predicted = [int(score >= 50.0) for score in scores]
    tp = sum(p == 1 and y == 1 for p, y in zip(predicted, labels, strict=True))
    tn = sum(p == 0 and y == 0 for p, y in zip(predicted, labels, strict=True))
    fp = sum(p == 1 and y == 0 for p, y in zip(predicted, labels, strict=True))
    fn = sum(p == 0 and y == 1 for p, y in zip(predicted, labels, strict=True))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    brier = (
        sum(
            (score / 100.0 - label) ** 2
            for score, label in zip(scores, labels, strict=True)
        )
        / len(scores)
    )
    return EvaluationReport(
        "EVALUATED",
        len(scores),
        {
            "accuracy": (tp + tn) / len(scores),
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
            "false_negative_rate": fn / (fn + tp) if fn + tp else 0.0,
            "brier_score_if_interpreted_as_probability": brier,
        },
        (
            "Metrics describe the supplied fixture; scores remain uncalibrated "
            "unless separately fitted."
        ),
    )
