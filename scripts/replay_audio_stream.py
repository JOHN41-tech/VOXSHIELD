#!/usr/bin/env python3
"""Replay a local audio file through the Phase 7 streaming engine."""

from __future__ import annotations

import argparse
import asyncio

from voxshield.streaming.audio_sources import replay_audio
from voxshield.streaming.config import StreamingConfig
from voxshield.streaming.stream_manager import StreamManager


async def main(path: str, stream_id: str, realtime: bool) -> None:
    config = StreamingConfig(replay_realtime=realtime)
    session = StreamManager(config).create(stream_id)
    await session.start()
    try:
        for chunk in replay_audio(path, stream_id, config, realtime=realtime):
            await session.ingest(chunk)
    finally:
        await session.stop()
    print(
        {
            "stream_id": stream_id,
            "state": session.state.value,
            "events": len(session.events.events()),
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--stream-id", default="replay")
    parser.add_argument("--no-realtime", action="store_true")
    args = parser.parse_args()
    asyncio.run(main(args.path, args.stream_id, not args.no_realtime))
