#!/bin/bash
set -euo pipefail
PROJECT_DIR="/mnt/storage/project"
DEMO_PORT="${DEMO_PORT:-7860}"
PY="/opt/conda/envs/conda_env/bin/python"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONHASHSEED=0
export DEMO_VLLM_URL="${DEMO_VLLM_URL:-http://127.0.0.1:8000/v1/chat/completions}"
export DEMO_VLLM_MODEL="${DEMO_VLLM_MODEL:-model_v2_final}"
export DEMO_V1_URL="${DEMO_V1_URL:-http://127.0.0.1:8001/v1/chat/completions}"
export DEMO_V1_MODEL="${DEMO_V1_MODEL:-model_v1}"
export DEMO_RAW_QWEN3_URL="${DEMO_RAW_QWEN3_URL:-http://127.0.0.1:8002/v1/chat/completions}"
export DEMO_RAW_QWEN3_MODEL="${DEMO_RAW_QWEN3_MODEL:-qwen3_8b_base}"

pkill -9 -f uvicorn || true
sleep 1
cd "${PROJECT_DIR}"
nohup "${PY}" -m uvicorn demo.app:app --host 0.0.0.0 --port "${DEMO_PORT}" >/tmp/demo_web.log 2>&1 &
echo $! > /tmp/demo_web.pid

for i in $(seq 1 20); do
  if "${PY}" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${DEMO_PORT}/api/health', timeout=2).read()" >/dev/null 2>&1; then
    echo "Demo Web restarted (PID $(cat /tmp/demo_web.pid))"
    "${PY}" -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:${DEMO_PORT}/api/health').read().decode())"
    exit 0
  fi
  sleep 1
done
cat /tmp/demo_web.log >&2 || true
exit 1
