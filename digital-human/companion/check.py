"""Check private model, speech and interruption behavior over loopback."""

import asyncio
import json
import os
import time
from uuid import uuid4

import numpy as np
from websockets.asyncio.client import connect


async def test_conversation() -> None:
    """Check real audio, its ASR round trip, and turn isolation."""
    async with connect(
        f"ws://127.0.0.1:{os.getenv('TEST_PORT', '18644')}/ws"
    ) as socket:
        ready = json.loads(await socket.recv())
        print(ready)
        active = str(uuid4())
        await socket.send(
            json.dumps(
                {
                    "id": active,
                    "text": "我今天有点难过，想找个人说说话。",
                    "voice": True,
                }
            )
        )
        started = time.perf_counter()
        text = ""
        audio = bytearray()
        async with asyncio.timeout(30):
            while True:
                packet = await socket.recv()
                elapsed = round((time.perf_counter() - started) * 1000)
                if isinstance(packet, bytes):
                    assert packet[:36].decode() == active
                    if not audio:
                        print("first audio", elapsed)
                    audio.extend(packet[36:])
                    continue
                event = json.loads(packet)
                assert event["id"] == active and event["type"] != "error", event
                if event["type"] == "emotion":
                    print("reaction", elapsed, event)
                if event["type"] == "text":
                    if not text:
                        print("first text", elapsed)
                    text += event["content"]
                if event["type"] == "done":
                    break
        print(text, len(audio))
        assert audio and text
        signal = np.frombuffer(audio, dtype="<i2")
        positions = np.arange(0, signal.size, ready["rate"] / 16000)
        pcm = signal[positions.astype(int)].tobytes()
        second = str(uuid4())
        await socket.send(second.encode() + b"1" + pcm[:800000])
        async with asyncio.timeout(20):
            transcript = json.loads(await socket.recv())
            print(transcript)
            assert transcript["type"] == "transcript"
            while not isinstance(await socket.recv(), bytes):
                pass
            await socket.send('{"type":"stop"}')
            last = str(uuid4())
            await socket.send(
                json.dumps(
                    {
                        "id": last,
                        "text": "我过了考试，好开心！",
                        "voice": False,
                    }
                )
            )
            found = False
            while True:
                packet = await socket.recv()
                if isinstance(packet, bytes):
                    assert not found
                    continue
                event = json.loads(packet)
                if event["id"] == last:
                    found = True
                    if event["type"] == "emotion":
                        print(event)
                        assert event["avatar_expression"] == "joy"
                    if event["type"] == "done":
                        break
                else:
                    assert not found
            print("interruption and mute passed")


if __name__ == "__main__":
    asyncio.run(test_conversation())
