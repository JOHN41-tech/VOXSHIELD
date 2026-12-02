# Phase 7 implementation plan

## Verified repository contracts

- Python `>=3.12`; runtime dependencies are intentionally minimal (`numpy`, `scipy`, `soundfile`). Optional ML, speaker, API, and developer extras remain optional.
- `voxshield.audio.streaming.StreamingProcessor` already provides a low-level rolling buffer, canonical-rate conversion, overlap/hop window geometry, and log-mel feature windows. It does not provide chunk metadata/sequence validation, lifecycle state, VAD events, bounded inference scheduling, or Phase 4–6 orchestration.
- Phase 1's canonical audio contract is mono float waveform at 16 kHz. The existing `AudioConfig` and VAD implementation remain the source of truth.
- Phase 4's `SynthSpeechDetector.score_segments()` accepts log-mel feature arrays and returns independent `SegmentScore` objects. `UnavailableDetector` must remain an explicit unavailable result, never a fabricated score.
- Phase 5's `VerificationService.verify()` accepts an `AudioSource`, requires an explicitly selected profile ID, and returns independent `VerificationResult` semantics (`MATCH`, `NON_MATCH`, `INCONCLUSIVE`). No automatic enrollment or profile selection is allowed.
- Phase 6's `analyze_prosody()` accepts a mono waveform and sample rate, optionally loads an explicitly selected behavioral baseline, and returns an independent `ProsodyAnalysisResult`.

## Task breakdown and commit policy

Each task is implemented with focused tests, then committed and pushed before the next task.

1. **Repository integration plan** — document contracts, boundaries, and task order.
2. **Streaming configuration and data contracts** — add validated settings, chunks, windows, event/state/result schemas.
3. **Chunk ingestion and discontinuity tracking** — validate ordering, duplicates, gaps, metadata, and explicit recovery markers.
4. **Bounded rolling buffer and sliding windows** — adapt/reuse the existing processor with stream timeline, overflow policy, and gap-safe windows.
5. **VAD controller** — reuse Phase 1 VAD and expose speech transitions/eligibility without treating gaps as silence.
6. **Independent service adapters** — connect Phase 4, Phase 5, and Phase 6 with separate result/error semantics.
7. **Bounded inference scheduler** — async workers, queue limits, per-service limits, timeouts, cancellation, and drop accounting.
8. **Stream lifecycle and manager** — valid state transitions, multiple stream isolation, stop/reset/recovery, resource cleanup.
9. **Events and rolling results** — structured privacy-safe events, callback/queue delivery, ordering/staleness, retention.
10. **Metrics and load benchmark** — stage latency, throughput, queue depth, dropped windows, gaps, and bounded-load behavior.
11. **Replay/microphone CLI** — deterministic file replay at playback rate; microphone adapter/listing when optional capture dependency and hardware permit.
12. **Integration/regression tests** — replay end-to-end, service isolation, discontinuity recovery, multiple windows, shutdown, and prior-phase regression checks.
13. **Documentation and final verification** — document actual behavior, measurements, hardware/dependency blockers, privacy, and Phase 8 interface.

## Scope protections

Phase 7 publishes separate synthetic-detection, speaker-verification, and prosody results. It does not combine them into an impersonation-risk score, make policy decisions, block calls, terminate calls, or persist raw audio by default. Audio exists in memory only while buffered or being processed; stream termination clears buffers subject to already-running task cleanup.
