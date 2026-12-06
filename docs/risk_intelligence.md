# Phase 8 Risk Intelligence Engine

## Purpose and boundary

Phase 8 consumes independent Phase 4 synthetic-detection results, Phase 5 speaker-verification decisions, Phase 6 prosody analysis, Phase 7 streaming metadata, and explicitly supplied structured context. It produces a versioned, privacy-safe `RiskAssessment` for a future Phase 9 policy consumer. It does **not** block a call, terminate a session, suspend an account, notify a person, or execute a policy.

The engine is an explainable evidence fusion layer, not a replacement for the upstream detectors. Each source remains identifiable in the evidence and in the explanation. A missing, stale, failed, or unavailable source is not converted to a safe score and is not treated as malicious evidence.

## Score semantics and calibration

The baseline output is a bounded engineering score from 0 to 100. It is labeled `UNCALIBRATED`; it is not a probability, accuracy claim, or expected loss. The configurable thresholds in `configs/risk_engine.yaml` produce LOW, MODERATE, HIGH, or CRITICAL categories only when the evidence is sufficient. Otherwise the assessment is `INSUFFICIENT_EVIDENCE`.

`RiskCalibrator` defines the future calibration boundary. No calibrated probability is emitted without a representative, risk-labeled dataset and a recorded calibration result. The evaluation module returns `NOT_AVAILABLE` for an empty labeled fixture. With explicit binary labels it reports threshold metrics and a diagnostic Brier value, while clearly stating that the score is not a probability unless separately calibrated.

## Reliability and context

Validation checks stream association, timestamps, freshness, duplicate identifiers, finite values, ranges, and completed-result structure. Reliability is source-specific. Inconclusive verification and unavailable services are unusable evidence, not positive or negative identity proof. Poor-quality audio does not become reliable synthetic evidence.

Context is opt-in and structured. Supported indicators include financial action, sensitive information, account change, urgency, secrecy, and claimed/expected role mismatch. Unknown context remains unknown. The engine does not infer context from a transcript system and does not persist raw transcripts.

## Correlation, overlap, contradiction, and time

Window and event identifiers are deduplicated. Stream identifiers isolate conversations. Overlapping windows are retained as traceable evidence but temporal history uses bounded retention and a median-style session aggregation to avoid repeatedly counting the same signal as independent proof. Out-of-order events are accepted only after validation and stale assessments are filtered by configured freshness.

Contradictory source evidence is represented explicitly in features and explanations. It reduces confidence and can prevent a definitive category; it does not get silently averaged away. Phase 7 gaps and dropped windows reduce completeness and confidence but are not malicious indicators.

## Privacy

Evidence contracts reject raw audio, embeddings, and raw transcript fields. The default configuration does not persist raw audio, embeddings, or raw transcripts. Explanations contain source names, bounded scores, statuses, limitations, missing evidence, and recommendation hints suitable for Phase 9 consumption; they do not needlessly include personal data.

## CLI and saved evaluation

The dependency-free evaluation command accepts a JSON fixture and never reads audio:

```bash
voxshield risk evaluate --input risk_fixture.json
voxshield risk evaluate --input risk_fixture.json --human
```

The fixture may be an object such as `{"scores": [10, 80], "labels": [0, 1]}` or a list such as `[{"score": 10, "label": 0}]`. Labels must be explicit binary risk labels. Empty labels return `NOT_AVAILABLE` and a non-success exit code; this is intentional and prevents an absent evaluation set from being reported as a passing result. This command evaluates supplied assessment scores; it does not implement policy execution.

The runtime integration point is `RiskService`, which accepts context, Phase 4–7 inputs, validates them, builds normalized features, performs baseline fusion, records bounded history, and returns an assessment plus traceable explanations.

## Performance and evaluation status

The implementation is designed for bounded in-memory evidence and does not claim a measured latency or throughput result. Benchmarking requires a representative workload and environment and has not been declared here. Model quality evaluation and calibration are unavailable until risk-labeled data is supplied; no fabricated performance improvement or calibrated result is included.

## Phase 9 interface

Phase 9 may consume the assessment category, engineering score, calibration status, evidence completeness, reliability, contradictions, explanations, uncertainty reasons, missing sources, and recommendation hints. Phase 9 remains responsible for any human-reviewed or product policy decision. Keeping this boundary explicit prevents a risk estimate from becoming an implicit enforcement action.
