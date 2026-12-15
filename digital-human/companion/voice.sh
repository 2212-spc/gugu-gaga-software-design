#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="$TTS_GPU" OMP_NUM_THREADS=3
exec "$VOICE_PYTHON" -m uvicorn companion.voice:app --host 127.0.0.1 --port "$VOICE_PORT" --no-access-log
