#!/usr/bin/env bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="$LLM_GPU"
exec "$LLM_PYTHON" -m vllm.entrypoints.openai.api_server \
  --model "$LLM_DIR" --served-model-name "$LLM_NAME" \
  --host 127.0.0.1 --port "$LLM_PORT" --max-model-len 8192 --max-num-seqs 4 \
  --dtype bfloat16 --gpu-memory-utilization "$GPU_UTIL" --enforce-eager \
  --cpu-offload-gb "$CPU_OFFLOAD_GB"
