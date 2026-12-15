#!/bin/bash
set -euo pipefail

PROJECT_DIR="/mnt/storage/project"
V2_DIR="${DEMO_MODEL_DIR:-/mnt/storage/model_v2_final}"
V1_DIR="${DEMO_V1_DIR:-/mnt/storage/model_v1}"
RAW_DIR="${DEMO_RAW_QWEN3_DIR:-/mnt/storage/models/Qwen3-8B}"
GPU1_MODEL="${DEMO_GPU1_ACTIVE:-qwen3_8b_base}"

DEMO_PORT="${DEMO_PORT:-7860}"
PY="/opt/conda/envs/conda_env/bin/python"
VLLM_BIN="/opt/conda/envs/conda_env/bin/vllm"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export PYTHONHASHSEED=0
export DEMO_VLLM_URL="http://127.0.0.1:8000/v1/chat/completions"
export DEMO_VLLM_MODEL="model_v2_final"
export DEMO_V1_URL="http://127.0.0.1:8001/v1/chat/completions"
export DEMO_V1_MODEL="model_v1"
export DEMO_RAW_QWEN3_URL="http://127.0.0.1:8002/v1/chat/completions"
export DEMO_RAW_QWEN3_MODEL="qwen3_8b_base"

bash "${PROJECT_DIR}/demo/stop_demo.sh" || true

echo "[1/3] GPU 0 启动决赛微调模型 model_v2_final (port 8000, FP8, 16K)..."
CUDA_VISIBLE_DEVICES=0 nohup "${VLLM_BIN}" serve "${V2_DIR}" \
  --host 127.0.0.1 --port 8000 \
  --served-model-name "${DEMO_VLLM_MODEL}" \
  --tensor-parallel-size 1 \
  --max-model-len 16384 \
  --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  --generation-config vllm \
  --max-num-seqs 16 \
  --quantization fp8 \
  >/tmp/demo_vllm.log 2>&1 &
echo $! > /tmp/demo_vllm.pid

if [ "${GPU1_MODEL}" = "model_v1" ]; then
  echo "[2/3] GPU 1 启动初赛模型 model_v1 (port 8001, FP8, 16K)..."
  CUDA_VISIBLE_DEVICES=1 nohup "${VLLM_BIN}" serve "${V1_DIR}" \
    --host 127.0.0.1 --port 8001 \
    --served-model-name "${DEMO_V1_MODEL}" \
    --tensor-parallel-size 1 \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.85 \
    --enable-prefix-caching \
    --generation-config vllm \
    --max-num-seqs 16 \
    --quantization fp8 \
    >/tmp/demo_gpu1.log 2>&1 &
  echo $! > /tmp/demo_gpu1.pid
  GPU1_PORT=8001
else
  echo "[2/3] GPU 1 启动原始未微调 Qwen3-8B (port 8002, FP8, 16K)..."
  CUDA_VISIBLE_DEVICES=1 nohup "${VLLM_BIN}" serve "${RAW_DIR}" \
    --host 127.0.0.1 --port 8002 \
    --served-model-name "${DEMO_RAW_QWEN3_MODEL}" \
    --tensor-parallel-size 1 \
    --max-model-len 16384 \
    --gpu-memory-utilization 0.85 \
    --enable-prefix-caching \
    --generation-config vllm \
    --max-num-seqs 16 \
    --quantization fp8 \
    >/tmp/demo_gpu1.log 2>&1 &
  echo $! > /tmp/demo_gpu1.pid
  GPU1_PORT=8002
fi

_wait_port() {
  local port=$1
  local name=$2
  local logf=$3
  for i in $(seq 1 120); do
    if "${PY}" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${port}/health', timeout=2).read()" >/dev/null 2>&1; then
      echo "  ✓ ${name} 就绪: http://127.0.0.1:${port}"
      return 0
    fi
    sleep 1
  done
  echo "  ! ERROR: ${name} (:${port}) 启动超时，日志尾部：" >&2
  tail -n 25 "${logf}" >&2 || true
  return 1
}

_wait_port 8000 "model_v2_final" /tmp/demo_vllm.log
_wait_port "${GPU1_PORT}" "${GPU1_MODEL}" /tmp/demo_gpu1.log

echo "[3/3] 启动多模型 A/B 对照 FastAPI 演示服务 (port ${DEMO_PORT})..."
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
