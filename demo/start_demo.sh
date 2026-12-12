#!/bin/bash
set -euo pipefail

PROJECT_DIR="/mnt/storage/project"
MODEL_DIR="${DEMO_MODEL_DIR:-/mnt/storage/model_v2_final}"
VLLM_PORT="${DEMO_VLLM_PORT:-8000}"
DEMO_PORT="${DEMO_PORT:-7860}"
PY="/opt/conda/envs/conda_env/bin/python"
VLLM_BIN="/opt/conda/envs/conda_env/bin/vllm"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PYTHONHASHSEED=0
export DEMO_VLLM_URL="http://127.0.0.1:${VLLM_PORT}/v1/chat/completions"
export DEMO_VLLM_MODEL="model_v2_final"

bash "${PROJECT_DIR}/demo/stop_demo.sh" || true

echo "[1/2] 启动本地 vLLM 服务 (TP=2, FP8, Prefix Caching)..."
nohup "${VLLM_BIN}" serve "${MODEL_DIR}" \
  --host 127.0.0.1 --port "${VLLM_PORT}" \
  --served-model-name "${DEMO_VLLM_MODEL}" \
  --tensor-parallel-size 2 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  --generation-config vllm \
  --max-num-seqs 16 \
  --quantization fp8 \
  >/tmp/demo_vllm.log 2>&1 &
echo $! > /tmp/demo_vllm.pid

READY=0
for i in $(seq 1 180); do
  if "${PY}" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${VLLM_PORT}/health', timeout=2).read()" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 1
done
if [ "${READY}" -ne 1 ]; then
  echo "ERROR: vLLM 启动超时，日志尾部：" >&2
  tail -n 50 /tmp/demo_vllm.log >&2 || true
  exit 1
fi
echo "vLLM 已就绪: http://127.0.0.1:${VLLM_PORT}"

echo "[2/2] 启动 FastAPI 演示服务 (port ${DEMO_PORT})..."
cd "${PROJECT_DIR}"
nohup "${PY}" -m uvicorn demo.app:app --host 0.0.0.0 --port "${DEMO_PORT}" >/tmp/demo_web.log 2>&1 &
echo $! > /tmp/demo_web.pid

for i in $(seq 1 30); do
  if "${PY}" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${DEMO_PORT}/api/health', timeout=2).read()" >/dev/null 2>&1; then
    echo "Demo Web 已就绪: http://127.0.0.1:${DEMO_PORT}"
    "${PY}" -c "import urllib.request; print(urllib.request.urlopen('http://127.0.0.1:${DEMO_PORT}/api/health').read().decode())"
    exit 0
  fi
  sleep 1
done
echo "ERROR: FastAPI 启动失败，日志：" >&2
cat /tmp/demo_web.log >&2 || true
exit 1
