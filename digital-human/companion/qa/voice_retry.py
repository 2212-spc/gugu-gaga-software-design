"""Regression checks for speaker retries, cancellations and audio boundaries."""

from collections.abc import Iterator
from threading import Event
from unittest.mock import patch

import numpy as np
from numpy.typing import NDArray

from companion import voice


def test_retry() -> None:
    """Reject a bad tail before any prefix leaks, then play one complete retry."""
    first = np.full(voice.WINDOW, 0.1, dtype=np.float32)
    tail = np.full(voice.WINDOW, -0.1, dtype=np.float32)
    good = np.full(voice.WINDOW, 0.3, dtype=np.float32)
    request = voice.Utterance(text="谢谢你这么说，我听了心里暖暖的。")

    def fake_candidate(text: str, seed: int) -> Iterator[NDArray[np.float32]]:
        """Return a mismatching last window only on the initial attempt."""
        assert text == request.text
        if seed == 4412:
            yield first
            yield tail
        else:
            yield good
            yield good

    def fake_margin(samples: NDArray[np.float32]) -> float:
        """Model a mismatch only on the final samples."""
        return -0.02 if samples[-1] < 0 else 0.02

    with patch.object(voice, "candidate", fake_candidate):
        with patch.object(voice, "margin", fake_margin):
            output = list(voice.synthesis(request))
            assert output == [(good * 32767).astype("<i2").tobytes()] * 2
            cancelled = Event()
            cancelled.set()
            assert not list(voice.synthesis(request, cancelled))
        with patch.object(voice, "margin", return_value=-0.02):
            try:
                next(voice.synthesis(request))
            except voice.VoiceMismatch:
                pass
            else:
                raise AssertionError("Rejected PCM escaped verification")


if __name__ == "__main__":
    test_retry()
    print("Retry, tail rejection, cancellation and fail-closed checks passed")
