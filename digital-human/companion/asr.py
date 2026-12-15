"""本地 ASR：sherpa-onnx + SenseVoice（中英日韩粤）。

前端以 16kHz 单声道 pcm_s16le 直传，无需 ffmpeg 转码。
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

MODEL_DIR = Path(os.getenv("ASR_DIR", "models/asr-sensevoice"))


class ASRAdapter:
    """Decode a single local, mono PCM utterance on CPU."""

    def __init__(self) -> None:
        """Create an unloaded adapter without touching the microphone."""
        self.ok = False
        self.backend = "none"
        self._rec: Any = None

    def load(self) -> None:
        """Load the local SenseVoice model before accepting requests."""
        model = MODEL_DIR / "model.int8.onnx"
        tokens = MODEL_DIR / "tokens.txt"
        if not model.exists() or not tokens.exists():
            raise FileNotFoundError(f"Missing SenseVoice assets in {MODEL_DIR}")
        try:
            import sherpa_onnx

            self._rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model),
                tokens=str(tokens),
                use_itn=True,
                language="zh",
                num_threads=2,
            )
            self.ok = True
            self.backend = "sherpa-onnx-sense-voice"
        except Exception:  # noqa: BLE001
            self.ok = False
            self.backend = "none"
            raise

    async def transcribe_pcm(self, pcm: bytes, sample_rate: int = 16000) -> str:
        """Recognize signed PCM without retaining the recording."""
        if not self.ok or self._rec is None:
            raise RuntimeError("本地 ASR 未就绪")
        import numpy as np

        samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        if samples.size < sample_rate * 0.2:
            return ""
        loop = asyncio.get_running_loop()

        def run() -> str:
            """Decode one independent stream and return its transcript."""
            stream = self._rec.create_stream()
            stream.accept_waveform(sample_rate, samples)
            self._rec.decode_stream(stream)
            return str(stream.result.text).strip()

        return await loop.run_in_executor(None, run)


ASR = ASRAdapter()
