# Phase 8 Risk Intelligence implementation plan

## Verified integration contracts

- Phase 4 exposes `SegmentScore` through `SynthSpeechDetector.score_segments()` and Phase 7 wraps the result in `ServiceResult` under `synthetic_detection`. The source probability is preserved as detector output; it is not assumed calibrated by the risk layer.
- Phase 5 exposes `VerificationResult` with `MATCH`, `NON_MATCH`, and `INCONCLUSIVE` semantics. Phase 7 serializes decision, similarity, quality, and profile version under `speaker_verification`; an explicit profile is required.
- Phase 6 exposes `ProsodyAnalysisResult.as_dict()` with analysis status, quality, baseline comparison, feature deviations, warnings, and latency under `prosody_analysis`.
- Phase 7 provides `AnalysisWindow` stream/window identifiers and time ranges, `WindowAnalysisResult` with independent service results, and privacy-safe `StreamEvent` metadata for gaps, drops, delays, and completion.
- No existing risk-intelligence, calibration, risk-history, or evidence-fusion implementation exists.
- Existing datasets distinguish speech/model tasks and do not automatically provide ground truth for impersonation risk. Risk performance metrics must remain not-run unless a valid risk-labeled fixture is supplied.

## Architecture and boundaries

`voxshield.risk` will separate contracts, collection, validation, reliability, context, feature construction, fusion, calibration, temporal aggregation, explanations, and service orchestration. Raw audio and embeddings are rejected from serialized risk evidence. Phase 8 produces assessments and recommendation hints only; Phase 9 owns policy execution.

The initial fusion model will be a documented, configurable rule-based reference system. It will preserve source semantics, down-weight or mark unreliable evidence, cap repeated overlapping contributions, explicitly represent contradictions, and return provisional/insufficient statuses instead of treating missing evidence as low risk. It will not claim calibrated probabilities.

## Incremental task order

1. Repository inspection and implementation plan.
2. Versioned evidence, context, and assessment contracts.
3. Evidence collector for Phase 4–7 results/events.
4. Validation, duplicate/stale handling, and stream/window association.
5. Per-source reliability assessment.
6. Structured context indicator engine.
7. Normalized feature builder.
8. Transparent baseline fusion and risk categorization.
9. Calibration interface with explicit uncalibrated status.
10. Temporal aggregation and bounded risk history.
11. Deterministic explanation generation.
12. Risk service orchestration and Phase 9 output interface.
13. Evaluation metrics/ablation readiness and CLI.
14. Integration/regression/performance tests.
15. Documentation and final verification.

Each task gets focused tests, a clean commit, and a push to `origin/main` before the next task.
