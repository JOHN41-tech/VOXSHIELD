# VOXSHIELD Phase 7 Streaming Engine

Phase 7 provides resource-bounded, in-memory streaming orchestration around the existing Phase 1, 4, 5, and 6 components. It does not calculate a combined impersonation-risk score, make a policy decision, block a call, or terminate a session.

## Data path

A `StreamManager` creates one isolated `StreamSession` per stream ID. Each session validates incoming `AudioChunk` objects with `ChunkReceiver`, records duplicates/out-of-order input and sequence gaps, appends accepted chunks to a bounded `AudioBuffer`, and asks `WindowManager` for complete overlapping `AnalysisWindow` objects. Windows that would cross an explicit gap are skipped; missing audio is never zero-filled or treated as silence.

`VadController` reuses the Phase 1 `EnergyVadDetector` and emits speech-started and speech-ended events. A discontinuity ends active speech and is reported as a gap, not as an ordinary silence transition.

`InferenceScheduler` owns a bounded queue and worker set. It applies the configured drop-oldest or drop-newest policy, enforces per-window timeouts, and returns a `WindowAnalysisResult` containing separate service results:

- `synthetic_detection`: Phase 4 log-mel detector result or an explicit unavailable/failed status;
- `speaker_verification`: Phase 5 result only when an explicit profile ID is configured;
- `prosody_analysis`: Phase 6 waveform analysis result.

No service output is combined into a risk score.

## Resource and privacy behavior

Audio is retained only in bounded in-memory buffers and active analysis tasks. The rolling buffer has a configured maximum duration and explicitly counts overflowed samples. Events and result metadata do not contain raw audio or embeddings. Stopping a session stops workers, drains completed results, clears rolling audio, resets window/VAD state, and publishes `STREAM_STOPPED`.

Event delivery and result retention are bounded. Event payloads should contain identifiers, timing, status, and diagnostics only. Applications should not place waveforms or embeddings into custom event payloads.

## Input workflows

`replay_audio()` reads a canonical 16 kHz file with `soundfile`, yields fixed-size `AudioChunk` objects, and can run at playback speed or as fast as possible. The `scripts/replay_audio_stream.py` command runs this path.

`MicrophoneSource` is an optional `sounddevice` adapter. It provides device listing, fixed-size callback capture, clean stop/close behavior, and explicit errors when the optional dependency or capture hardware is unavailable. The `scripts/start_microphone_stream.py` command exposes it.

## Configuration defaults

The default configuration is 16 kHz mono, 200 ms chunks, 3-second analysis windows, 750 ms hop, a 12-second rolling buffer, bounded worker/queue counts, five-second inference timeouts, and drop-oldest backpressure. These are engineering defaults, not a claim of production calibration.

## Measurement

`StreamingMetrics` records chunks, windows, gaps, drops, throughput, median latency, and maximum latency. The scheduler exposes submitted, completed, dropped, timed-out, failed, and current queue-depth statistics. Production deployments should collect snapshots over representative hardware and model configurations; this repository’s deterministic tests validate bounded behavior but are not a production performance certification.

## Tests and known environment limits

Focused Phase 7 tests cover contracts, chunk sequencing, bounded buffering, overlapping windows, gap safety, VAD transitions, independent service adapters, scheduler backpressure, lifecycle isolation, event retention, replay geometry, metrics, and end-to-end replay orchestration. The microphone path cannot be hardware-validated in a headless environment and remains an optional adapter.

## Phase 8 interface

Phase 8 may consume `WindowAnalysisResult` or its serialized `as_dict()` representation. It should treat `synthetic_detection`, `speaker_verification`, and `prosody_analysis` as separate evidence streams with explicit statuses, unavailable states, latency, quality, and gap metadata. Phase 8—not Phase 7—owns any calibration, evidence fusion, risk score, threshold, escalation, or policy interpretation.
