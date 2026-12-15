#!/usr/bin/env bash
# Shared by install.sh, start.sh and download-models.sh. Resolve paths from this checkout.
set -euo pipefail
umask 077
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
set -a
if [[ -f .env ]]; then source ./.env; fi
: "${PYTHON_BIN:=python3.12}"
: "${API_PYTHON:=$PWD/.venv-api/bin/python}"
: "${LLM_PYTHON:=$PWD/.venv-model/bin/python}"
: "${VOICE_PYTHON:=$PWD/.venv-voice/bin/python}"
: "${LLM_DIR:=$PWD/models/qwen3-v1}"
: "${TTS_DIR:=$PWD/models/qwen-base}"
: "${ASR_DIR:=$PWD/models/asr-sensevoice}"
: "${LLM_MODE:=managed}"
: "${LLM_NAME:=qiguang}"
: "${LLM_GPU:=0}"
: "${TTS_GPU:=1}"
: "${GPU_UTIL:=0.83}"
: "${CPU_OFFLOAD_GB:=0}"
: "${WEB_PORT:=18644}"
: "${LLM_PORT:=8001}"
: "${VOICE_PORT:=18645}"
: "${START_TIMEOUT:=300}"
: "${ISOLATE:=1}"
export PYTHON_BIN API_PYTHON LLM_PYTHON VOICE_PYTHON LLM_DIR TTS_DIR ASR_DIR
export LLM_MODE LLM_NAME LLM_GPU TTS_GPU GPU_UTIL CPU_OFFLOAD_GB WEB_PORT LLM_PORT VOICE_PORT START_TIMEOUT ISOLATE
set +a
case "$LLM_MODE:$ISOLATE" in
  managed:1|managed:0|existing:0) ;;
  *) echo "请配置 LLM_MODE=managed 或 existing。复用本机服务时需显式配置 ISOLATE=0。" >&2; exit 2 ;;
esac
export TMPDIR="$PWD/.tools/tmp" XDG_CACHE_HOME="$PWD/.tools/cache"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
mkdir -p logs "$TMPDIR" "$XDG_CACHE_HOME"
