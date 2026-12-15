"""Stream the single approved otter voice with local speaker checks."""

import asyncio
import logging
import os
import re
import struct
from collections.abc import AsyncIterator, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from threading import Event
from typing import Literal

import numpy as np
import torch
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from faster_qwen3_tts import FasterQwen3TTS
from numpy.typing import NDArray
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "companion/otter-context.wav"
REFERENCE_TEXT = (
    "唔，你来啦！我给你留了一盏小灯。今天过得怎么样呀？"
    "嗯，今天辛苦啦。你慢慢讲，我就在这儿陪着你。"
    "你看，月亮掉进水里啦。要不要跟我一起去捞呀？"
)
RATE = 24000
WINDOW = 46080
LOG = logging.getLogger("uvicorn.error")
with np.load(ROOT / "companion/calibration.npz", allow_pickle=False) as data:
    CENTER = torch.from_numpy(data["center"])
    DIRECTION = torch.from_numpy(data["direction"])


class Utterance(BaseModel):
    """Accept only the locked voice, including requests from older clients."""

    text: str = Field(min_length=1, max_length=256)
    speaker: Literal["puff"] = "puff"


@lru_cache(maxsize=1)
def load_model() -> FasterQwen3TTS:
    """Initialize the local speech model on its dedicated inference thread."""
    return FasterQwen3TTS.from_pretrained(
        os.getenv("TTS_DIR", str(ROOT / "models/qwen-base")),
        device="cuda:0",
        attn_implementation="sdpa",
        max_seq_len=1536,
        local_files_only=True,
    )


@torch.inference_mode()
def margin(samples: NDArray[np.float32]) -> float:
    """Compare local speaker features with the approved and drifted examples."""
    raw = load_model().model.model.extract_speaker_embedding(samples.copy(), RATE)
    vector = torch.nn.functional.normalize(raw.flatten().float(), dim=0).cpu()
    return float((vector - CENTER) @ DIRECTION)


def candidate(text: str, seed: int) -> Iterator[NDArray[np.float32]]:
    """Generate bounded PCM windows using one fixed reference and transcript."""
    torch.manual_seed(seed)
    stream = load_model().generate_voice_clone_streaming(
        text=text,
        language="Chinese",
        ref_audio=str(REFERENCE),
        ref_text=REFERENCE_TEXT,
        xvec_only=False,
        non_streaming_mode=True,
        append_silence=False,
        chunk_size=12,
        temperature=0.47,
        top_p=0.90,
        max_new_tokens=min(800, 8 * len(text) + 45),
    )
    pending = np.empty(0, dtype=np.float32)
    try:
        for samples, rate, _metadata in stream:
            if rate != RATE:
                raise ValueError(f"Unexpected voice rate {rate}")
            pending = np.concatenate((pending, samples.reshape(-1)))
            while len(pending) >= WINDOW:
                yield pending[:WINDOW]
                pending = pending[WINDOW:]
        if pending.size:
            yield pending
    finally:
        stream.close()


class VoiceMismatch(Exception):
    """Signal that further playback must stop to preserve voice identity."""


def verified_take(
    text: str,
    seed: int,
    cancelled: Event,
) -> NDArray[np.float32] | None:
    """Return one complete same-speaker phrase, or discard the entire take."""
    # Buffer only this phrase. Never publish an onset before checking its tail.
    pieces: list[NDArray[np.float32]] = []
    stream = candidate(text, seed)
    try:
        for segment in stream:
            if cancelled.is_set():
                return None
            if not pieces and segment.size == WINDOW and margin(segment) < 0.005:
                return None
            pieces.append(segment)
    finally:
        stream.close()
    if not pieces:
        return None
    samples = np.concatenate(pieces)
    syllables = len(re.findall(r"[\u3400-\u9fff]", text))
    if samples.size < RATE * max(0.24, syllables * 0.09):
        return None
    if not np.isfinite(samples).all() or np.max(np.abs(samples)) < 0.002:
        return None
    if samples.size < WINDOW:
        return samples if margin(samples) >= 0.005 else None
    # Half-window overlap catches short changes spanning adjacent packet edges.
    end = samples.size - WINDOW
    offsets = list(range(WINDOW // 2, end, WINDOW // 2))
    if end:
        offsets.append(end)
    for offset in offsets:
        if cancelled.is_set() or margin(samples[offset : offset + WINDOW]) < 0.002:
            return None
    return samples


def synthesis(
    request: Utterance,
    cancelled: Event | None = None,
) -> Iterator[bytes]:
    """Retry rejected takes privately and emit exactly one validated phrase."""
    stop = cancelled if cancelled is not None else Event()
    for seed in (4412, 226, 42, 939):
        if stop.is_set():
            return
        samples = verified_take(request.text, seed, stop)
        if samples is None:
            continue
        # Preserve the existing framed PCM protocol and cancel between packets.
        for offset in range(0, samples.size, WINDOW):
            if stop.is_set():
                return
            segment = samples[offset : offset + WINDOW]
            yield np.clip(segment * 32767, -32768, 32767).astype("<i2").tobytes()
        return
    raise VoiceMismatch


def prepare() -> None:
    """Warm the default voice and reject silent or missing reference audio."""
    request = Utterance(text="今晚的星星好亮呀，要不要陪我坐一会儿？")
    audio = b"".join(synthesis(request))
    if len(audio) < RATE or not any(audio):
        raise RuntimeError("Otter warmup returned no usable speech")
    print("Otter voice ready", len(audio) / (RATE * 2), "seconds", flush=True)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Keep CUDA graph creation and inference on one dedicated thread."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        app.state.pool = pool
        app.state.lock = asyncio.Lock()
        await asyncio.get_running_loop().run_in_executor(pool, prepare)
        yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)


@app.get("/health")
async def health() -> dict[str, bool | str]:
    """Report readiness and the warmed voice without synthesizing audio."""
    return {"ready": True, "default": "puff", "locked": True}


@app.post("/speech")
async def speech(request: Utterance, framed: bool = False) -> StreamingResponse:
    """Serialize graph access and end synthesis on client disconnect."""

    async def blocks() -> AsyncIterator[bytes]:
        """Pass PCM to HTTP as produced and release the iterator on exit."""
        loop = asyncio.get_running_loop()
        pool = app.state.pool
        async with app.state.lock:
            cancelled = Event()
            stream = synthesis(request, cancelled)
            try:
                while True:
                    block = await loop.run_in_executor(pool, next, stream, None)
                    if block is None:
                        break
                    yield struct.pack("!I", len(block)) + block if framed else block
            except VoiceMismatch:
                LOG.warning("Rejected mismatched speech. Text remains available.")
                if framed:
                    yield struct.pack("!I", 0)
            finally:
                cancelled.set()
                await loop.run_in_executor(pool, stream.close)

    return StreamingResponse(blocks(), media_type="application/octet-stream")
