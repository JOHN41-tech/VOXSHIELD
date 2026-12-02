#!/usr/bin/env python3
"""Start a local microphone stream when optional capture support is available."""

from __future__ import annotations

import argparse
import asyncio

from voxshield.streaming.audio_sources import MicrophoneSource, list_microphone_devices
from voxshield.streaming.config import StreamingConfig
from voxshield.streaming.stream_manager import StreamManager


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--stream-id", default="microphone")
    parser.add_argument("--seconds", type=float, default=10.0)
    args = parser.parse_args()
    if args.list_devices:
        print(list_microphone_devices())
        return
    asyncio.run(run_microphone(args.stream_id, args.seconds))


async def run_microphone(stream_id: str, seconds: float) -> None:
    config = StreamingConfig()
    source = MicrophoneSource(stream_id, config)
    session = StreamManager(config).create(stream_id)
    await session.start()
    source.start()
    try:
        deadline = asyncio.get_running_loop().time() + seconds
        while asyncio.get_running_loop().time() < deadline:
            chunk = source.read()
            if chunk is not None:
                await session.ingest(chunk)
            else:
                await asyncio.sleep(0.01)
    finally:
        source.stop()
        await session.stop()
    print({"stream_id": stream_id, "state": session.state.value})


if __name__ == "__main__":
    main()
